"""Fine-tune ImageNet-pretrained CNNs (ResNet50, EfficientNet-B0, ConvNeXt-tiny) on BDNeuro-MRI.

Usage (from the project root):
    python3 scripts/train_pretrained.py                           # no flags: every model in config.yaml x every seed
    python3 scripts/train_pretrained.py --arch resnet50 --seed 0  # one run (any flag switches to single-run mode)
    python3 scripts/train_pretrained.py --arch convnext_tiny --seed 1 --d8
    python3 scripts/train_pretrained.py --arch resnet50 --seed 0 --stage1-epochs 1 --stage2-epochs 1   # smoke test

Two stages, as in the proposal (config.yaml training.pretrained):
  stage 1: backbone frozen, only the new classification head trains; BatchNorm layers stay in eval mode.
           AdamW, lr 1e-3, 5 epochs.
  stage 2: every layer trains with a NEW AdamW: 1-epoch linear warmup to a peak lr of 1e-4, then cosine
           decay to 0, up to 25 epochs. Early stopping (patience) counts stage-2 epochs only.
The checkpoint is the epoch with the best validation macro-F1 over both stages. Loss, class weights,
augmentation (config.yaml training.augmentation; --d8 adds D8) and the grey -> 3-channel input are the
same as for the baseline CNN; inputs use ImageNet mean/std. The test split is never touched here.

Default checkpoint names (test.py reads the architecture from the checkpoint):
    <arch>_seed<N>.pt   <arch>_seed<N>_d8.pt   <arch>_seed<N>_rand.pt (--random-init control)
Each run also writes <out>.log.csv, <out>_val_preds.csv and, when finished, <out>.done.
Patience defaults to config.yaml training.early_stopping.patience. The proposal says 7; with 25 stage-2
epochs, a value of 25 or more switches early stopping off. Pass --patience 7 for the proposal setting.
"""
import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import load_config
from pretrained import (ARCHS, IMAGENET_MEAN, IMAGENET_STD, PretrainedDataset, build_model,
                        head_params)
from train import predict, save_val_preds


def default_out(cfg, arch, seed, d8=False, rand=False):
    tag = f"{arch}_seed{seed}" + ("_d8" if d8 else "") + ("_rand" if rand else "")
    return str(Path(cfg["outputs_dir"]) / "checkpoints" / f"{tag}.pt")


def set_backbone_trainable(model, trainable):
    # Stage 1 trains the new head only; stage 2 trains everything.
    head = {id(p) for p in head_params(model)}
    for p in model.parameters():
        p.requires_grad = trainable or id(p) in head


def set_train_mode(model, bn_eval):
    # model.train(), except BatchNorm layers stay in eval mode (running statistics frozen) in stage 1.
    model.train()
    if bn_eval:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def warmup_cosine(opt, warmup_steps, total_steps):
    # Linear warmup to the optimizer's lr, then cosine decay to 0 at total_steps. Stepped per batch.
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def train_one(cfg, args):
    tr = cfg["training"]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    norm = (IMAGENET_MEAN, IMAGENET_STD)
    train_ds = PretrainedDataset(cfg, "train", size=args.input_size, train=True, d8=args.d8, norm=norm)
    val_ds = PretrainedDataset(cfg, "val", classes=train_ds.classes, size=args.input_size, norm=norm)
    train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, args.batch_size, num_workers=args.workers)

    counts = np.bincount([y for _, y in train_ds.items], minlength=len(train_ds.classes))
    weight = None
    if counts.max() / counts.min() > cfg["data"]["imbalance_ratio_threshold"]:
        weight = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    model = build_model(args.arch, len(train_ds.classes), pretrained=not args.random_init,
                        drop_rate=args.dropout).to(device)
    steps_per_epoch = len(train_dl)
    stages = [(1, args.stage1_epochs), (2, args.stage2_epochs)]

    print(f"{len(train_ds)} train / {len(val_ds)} val images, device={device}, classes={train_ds.classes}")
    print(f"arch={args.arch} weights={'random init' if args.random_init else ARCHS[args.arch]} "
          f"seed={args.seed} d8={args.d8} wd={args.weight_decay} dropout={args.dropout} "
          f"stage1={args.stage1_epochs} ep @ {args.stage1_lr}, stage2={args.stage2_epochs} ep "
          f"peak {args.peak_lr} (warmup {args.warmup_epochs}) patience={args.patience} "
          f"class weights={None if weight is None else weight.tolist()}")
    if args.patience >= args.stage2_epochs:
        print(f"note: patience {args.patience} >= stage-2 epochs {args.stage2_epochs}, "
              f"so early stopping cannot trigger (the proposal says 7)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    log = Path(args.out).with_suffix(".log.csv")
    log.write_text("epoch,stage,lr,train_loss,val_acc,val_f1\n")

    best, bad, epoch, stop = -1.0, 0, 0, False
    for stage, n_epochs in stages:
        if n_epochs <= 0:
            continue
        if stage == 1:
            set_backbone_trainable(model, False)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                    lr=args.stage1_lr, weight_decay=args.weight_decay)
            sched = None
        else:
            set_backbone_trainable(model, True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.peak_lr,
                                    weight_decay=args.weight_decay)
            sched = warmup_cosine(opt, args.warmup_epochs * steps_per_epoch,
                                  n_epochs * steps_per_epoch)

        for _ in range(n_epochs):
            epoch += 1
            lr_start = opt.param_groups[0]["lr"]
            set_train_mode(model, bn_eval=(stage == 1 and args.batchnorm_eval))
            total = 0.0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                if sched:
                    sched.step()
                total += loss.item() * len(y)

            y_true, logits = predict(model, val_dl, device)
            y_pred = logits.argmax(1)
            f1 = f1_score(y_true, y_pred, average="macro")
            acc = (y_true == y_pred).mean()
            print(f"stage {stage} epoch {epoch:2d}  lr {lr_start:.2e}  train loss {total / len(train_ds):.4f}"
                  f"  val acc {acc:.3f}  val macro-F1 {f1:.3f}")
            with open(log, "a") as f:
                f.write(f"{epoch},{stage},{lr_start:.3e},{total / len(train_ds):.4f},{acc:.4f},{f1:.4f}\n")

            if f1 > best:
                best, bad = f1, 0
                torch.save({"model_state": model.state_dict(), "classes": train_ds.classes, "norm": norm,
                            "args": vars(args), "augmentation": tr["augmentation"], "epoch": epoch,
                            "stage": stage, "val_macro_f1": float(f1)}, args.out)
                save_val_preds(Path(args.out).with_suffix("").as_posix() + "_val_preds.csv",
                               val_ds.items, train_ds.classes, y_true, logits)
            elif stage == 2:
                bad += 1
                if bad >= args.patience:
                    print(f"early stop (no val macro-F1 gain for {args.patience} stage-2 epochs)")
                    stop = True
                    break
        if stop:
            break

    Path(args.out).with_suffix(".done").write_text(f"last epoch {epoch}, best val macro-F1 {best:.4f}\n")
    print(f"best val macro-F1 {best:.3f} -> {args.out}")


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="config.yaml")
    cfg = load_config(pre.parse_known_args()[0].config)
    tr = cfg["training"]
    pt = tr["pretrained"]
    s1, s2 = pt["stage1"], pt["stage2"]
    models = pt.get("models", list(ARCHS))

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--arch", choices=sorted(ARCHS), default=models[0])
    ap.add_argument("--seed", type=int, default=cfg["seeds"][0])
    ap.add_argument("--d8", action="store_true", help="add aspect jitter + downscale/blur augmentation")
    ap.add_argument("--random-init", action="store_true",
                    help="control: same architecture and schedule, random weights (checkpoint name gets _rand)")
    ap.add_argument("--stage1-epochs", type=int, default=s1["epochs"])
    ap.add_argument("--stage1-lr", type=float, default=s1["lr"])
    ap.add_argument("--stage2-epochs", type=int, default=s2["max_epochs"])
    ap.add_argument("--peak-lr", type=float, default=s2["peak_lr"])
    ap.add_argument("--warmup-epochs", type=int, default=s2["warmup_epochs"])
    ap.add_argument("--no-batchnorm-eval", dest="batchnorm_eval", action="store_false",
                    help="let BatchNorm update its statistics in stage 1 (config default: frozen)")
    ap.add_argument("--patience", type=int, default=tr["early_stopping"]["patience"])
    ap.add_argument("--batch-size", type=int, default=tr["batch_size"])
    ap.add_argument("--weight-decay", type=float,
                    default=tr["weight_decay"] if tr["weight_decay"] is not None else 0.01)
    ap.add_argument("--dropout", type=float, default=0.0, help="timm classifier-head dropout (timm default 0)")
    ap.add_argument("--input-size", type=int, default=tr["input_size"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None, help="default: outputs/checkpoints/<arch>_seed<N>[_d8][_rand].pt")
    ap.set_defaults(batchnorm_eval=bool(s1.get("batchnorm_eval", True)))
    args = ap.parse_args()

    if len(sys.argv) == 1:   # no flags: every model in the config, every seed, no D8
        print(f"batch mode: models {models}, seeds {cfg['seeds']}")
        for arch in models:
            for seed in cfg["seeds"]:
                out = default_out(cfg, arch, seed)
                if Path(out).exists():
                    done = Path(out).with_suffix(".done").exists()
                    print(f"[SKIP] {out} exists ({'finished' if done else 'no .done marker: may be incomplete'})")
                    continue
                a = argparse.Namespace(**vars(args))
                a.arch, a.seed, a.out = arch, seed, out
                train_one(cfg, a)
    else:
        if args.out is None:
            args.out = default_out(cfg, args.arch, args.seed, args.d8, args.random_init)
        train_one(cfg, args)


if __name__ == "__main__":
    main()
