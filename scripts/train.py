"""Train a small CNN on BDNeuro-MRI and save the best checkpoint.

Usage (from the project root):
    python3 scripts/train.py                      # no flags: every seed in config.yaml, no-D8 then D8
    python3 scripts/train.py --seed 1 --d8        # one run (any flag switches to single-run mode)
    python3 scripts/train.py --seed 0 --balance-format   # ablation: format-balanced sampling
    python3 scripts/train.py --seed 1 --lr 3e-4 --width 48

Default checkpoint names (the ones test.py looks for):
    cnn_seed<N>.pt  (no D8)      cnn_seed<N>_d8.pt  (D8)      cnn_seed<N>_bf.pt  (format-balanced)
In no-flag mode a checkpoint that already exists is skipped. Each finished run also writes
<out>.done; a checkpoint without it is from an interrupted run (or from before this marker existed).
Any flag you leave out falls back to config.yaml (or the default below), so set
training.baseline.max_epochs and training.early_stopping.patience there before a no-flag run.
Model selection uses validation macro-F1; the test split is never touched here.
Besides the checkpoint, the best epoch's per-image validation logits are saved
(<out>_val_preds.csv) so D14/D15 and error comparisons with the baseline can be done later.
"""
import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from common import list_dataset, load_config, load_exclusions, to_square_gray

class RandomDownscale:
    # Shrink by a random factor, then resize back: makes sharpness/resolution a weaker cue.

    def __init__(self, size, factor):
        self.size, self.factor = size, factor

    def __call__(self, img):
        f = random.uniform(*self.factor)
        small = max(8, int(self.size * f))
        return img.resize((small, small), 
                          Image.BICUBIC).resize((self.size, self.size), Image.BICUBIC)

class RandomBlur:
    # PIL Gaussian Blur with a random sigma (much faster than T.GaussianBlur on PIL Images).

    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(*self.sigma)))


def augmentation_steps(cfg, size, d8):
    # Train-time PIL transforms; every range comes from config.yaml (training.augmentation).
    aug = cfg["training"]["augmentation"]
    steps = [T.RandomRotation(aug["rotation_deg"])]
    if aug.get("horizontal_flip", True):
        steps.append(T.RandomHorizontalFlip())
    bc = aug.get("brightness_contrast")
    if isinstance(bc, dict):
        steps.append(T.ColorJitter(brightness=bc["brightness"], contrast=bc["contrast"]))
    if d8:
        aj, db = aug["aspect_jitter"], aug["random_downscale_blur"]
        steps.append(T.RandomApply(
            [T.RandomResizedCrop(size, scale=tuple(aj["crop_scale"]), ratio=tuple(aj["range"]))], p=aj["p"]))
        steps.append(T.RandomApply(
            [RandomDownscale(size, tuple(db["scale_range"])), RandomBlur(tuple(db["blur_sigma"]))], p=db["p"]))
    return steps


def is_nonsquare(path):
    # Original file shape (before letterboxing); reads only the header.
    with Image.open(path) as im:
        return im.size[0] != im.size[1]


class MRIDataset(Dataset):

    def __init__(self, cfg, split, classes=None, size=224, 
                 train=False, d8 = False, norm=None):
        skip = load_exclusions(cfg)
        recs = [r for r in list_dataset(cfg["data"]["root"])
                if r[0] == split and r[2].name not in skip]
        self.classes = classes or sorted({c for _, c, _ in recs})
        self.items = [(p, self.classes.index(c)) for _, c, p in recs]
        self.imgs = [to_square_gray(Image.open(p), size) for p, _ in self.items]
        self.nonsq = [is_nonsquare(p) for p, _ in self.items]   # used by --balance-format
        self.size = size
        steps = augmentation_steps(cfg, size, d8) if train else []
        steps += [T.ToTensor()]
        if norm:  # (mean, std) from the training images, computed in main()
            steps += [T.Normalize(*norm)]
        self.tf = T.Compose(steps)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, label = self.items[i]
        img = self.imgs[i]
        return self.tf(img), label

def train_stats(cfg, size, workers):
    # Mean and std of train pixels (after exclusions, no augmentation, no normalization).
    dl = DataLoader(MRIDataset(cfg, "train", size=size), 64, num_workers=workers)
    n = s = s2 = 0.0
    for x, _ in dl:
        n += x.numel()
        s += x.sum().item()
        s2 += (x ** 2).sum().item()
    mean = s / n
    return mean, (s2 / n - mean ** 2) ** 0.5


def format_weights(items, nonsq, cap):
    # Sampling weights that give square and non-square images equal weight inside each class.
    # A cell (class, format) gets weight class_size / (2 * cell_size), capped so a tiny cell
    # (3 non-square pituitary images) is not repeated hundreds of times. Weights are then
    # rescaled per class so the cap does not change how often each class is drawn.
    y = [lab for _, lab in items]
    cell, cls = Counter(zip(y, nonsq)), Counter(y)
    w = [min(cls[l] / (2 * cell[(l, n)]), cap) for l, n in zip(y, nonsq)]
    mass = Counter()
    for l, wi in zip(y, w):
        mass[l] += wi
    return [wi * cls[l] / mass[l] for l, wi in zip(y, w)]



class SmallCNN(nn.Module):
    """4 conv blocks -> global average pool -> linear. Input: 1 x size x size."""

    def __init__(self, n_classes, width=32, dropout=0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, width), block(width, width * 2),
                                      block(width * 2, width * 4), block(width * 4, width * 8))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(width * 8, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def predict(model, loader, device):
    """Return (true labels, predicted labels) as numpy arrays."""
    model.eval()
    ys, logits = [], []
    for x, y in loader:
        logits.append(model(x.to(device)).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(logits).numpy()

def save_val_preds(path, items, classes, y_true, logits):
    with open(path, 'w', newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "pred"] + 
                   [f"logit_{c}" for c in classes])
        for (p, _), t, l in zip(items, y_true, logits):
            w.writerow([str(p), classes[t], classes[l.argmax()]] + 
                       [f"{v:.5f}" for v in l])


def default_out(cfg, seed, d8, bf=False):
    tag = f"cnn_seed{seed}" + ("_d8" if d8 else "") + ("_bf" if bf else "")
    return str(Path(cfg["outputs_dir"]) / "checkpoints" / f"{tag}.pt")


def train_one(cfg, args):
    tr = cfg["training"]
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    norm = train_stats(cfg, args.input_size, args.workers)
    train_ds = MRIDataset(cfg, "train", size=args.input_size, train=True, d8=args.d8, norm=norm)
    val_ds = MRIDataset(cfg, "val", classes=train_ds.classes, size=args.input_size, norm=norm)
    if args.balance_format:
        w = format_weights(train_ds.items, train_ds.nonsq, args.format_cap)
        share = sum(wi for wi, n in zip(w, train_ds.nonsq) if n) / sum(w)
        print(f"balance-format: expected non-square share per epoch {share:.2f} "
              f"(raw {np.mean(train_ds.nonsq):.2f}), cap {args.format_cap}")
        sampler = WeightedRandomSampler(w, len(w), replacement=True)
        train_dl = DataLoader(train_ds, args.batch_size, sampler=sampler, num_workers=args.workers)
    else:
        train_dl = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers)
    val_dl = DataLoader(val_ds, args.batch_size, num_workers=args.workers)

    # class-weighted loss only when train is imbalanced (threshold from config.yaml)
    counts = np.bincount([y for _, y in train_ds.items], minlength=len(train_ds.classes))
    weight = None
    if counts.max() / counts.min() > cfg["data"]["imbalance_ratio_threshold"]:
        weight = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    model = SmallCNN(len(train_ds.classes), args.width, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best, bad = -1.0, 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(train_ds)} train / {len(val_ds)} val images, device={device}, classes={train_ds.classes}")
    print(f"seed={args.seed} d8={args.d8} balance_format={args.balance_format} lr={args.lr} "
          f"wd={args.weight_decay} epochs={args.epochs} patience={args.patience} "
          f"norm=({norm[0]:.4f}, {norm[1]:.4f}) class weights={None if weight is None else weight.tolist()}")

    log = Path(args.out).with_suffix(".log.csv")
    log.write_text("epoch,train_loss,val_acc,val_f1\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()

        y_true, logits = predict(model, val_dl, device)
        y_pred = logits.argmax(1)
        f1 = f1_score(y_true, y_pred, average="macro")
        acc = (y_true == y_pred).mean()
        print(f"epoch {epoch:2d}  train loss {total / len(train_ds):.4f}  val acc {acc:.3f}  val macro-F1 {f1:.3f}")
        with open(log, "a") as f:
            f.write(f"{epoch},{total / len(train_ds):.4f},{acc:.4f},{f1:.4f}\n")

        if f1 > best:
            best, bad = f1, 0
            torch.save({"model_state": model.state_dict(), "classes": train_ds.classes, "norm": norm,
                        "args": vars(args), "augmentation": tr["augmentation"], "epoch": epoch, "val_macro_f1": float(f1)}, args.out)
            save_val_preds(Path(args.out).with_suffix("").as_posix() + "_val_preds.csv",
                           val_ds.items, train_ds.classes, y_true, logits)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop (no val macro-F1 gain for {args.patience} epochs)")
                break

    Path(args.out).with_suffix(".done").write_text(f"last epoch {epoch}, best val macro-F1 {best:.4f}\n")
    print(f"best val macro-F1 {best:.3f} -> {args.out}")


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="config.yaml")
    cfg = load_config(pre.parse_known_args()[0].config)
    tr = cfg["training"]

    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--lr", type=float, default=tr["baseline"]["lr"])
    ap.add_argument("--epochs", type=int, default=tr["baseline"]["max_epochs"])
    ap.add_argument("--batch-size", type=int, default=tr["batch_size"])
    ap.add_argument("--weight-decay", type=float, default=tr["weight_decay"] if tr["weight_decay"] is not None else 0.01)
    ap.add_argument("--patience", type=int, default=tr["early_stopping"]["patience"])
    ap.add_argument("--input-size", type=int, default=tr["input_size"])
    ap.add_argument("--width", type=int, default=32, help="channels in the first conv block")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=cfg["seeds"][0])
    ap.add_argument("--d8", action="store_true", help="add aspect jitter + downscale/blur augmentation")
    ap.add_argument("--balance-format", action="store_true",
                    help="sample square and non-square images equally within each class")
    ap.add_argument("--format-cap", type=float, default=5.0,
                    help="largest sampling weight for a rare (class, format) cell")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None, help="default: outputs/checkpoints/cnn_seed<N>[_d8][_bf].pt")
    args = ap.parse_args()

    if len(sys.argv) == 1:   # no flags: every seed in config, without and with D8
        print(f"batch mode: seeds {cfg['seeds']}, epochs={args.epochs}, patience={args.patience}")
        for seed in cfg["seeds"]:
            for d8 in (False, True):
                out = default_out(cfg, seed, d8)
                if Path(out).exists():
                    done = Path(out).with_suffix(".done").exists()
                    print(f"[SKIP] {out} exists ({'finished' if done else 'no .done marker: may be incomplete'})")
                    continue
                a = argparse.Namespace(**vars(args))
                a.seed, a.d8, a.out = seed, d8, out
                train_one(cfg, a)
    else:
        if args.out is None:
            args.out = default_out(cfg, args.seed, args.d8, args.balance_format)
        train_one(cfg, args)


if __name__ == "__main__":
    main()