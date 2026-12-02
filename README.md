# BDNeuro-MRI brain tumor classification

Sections 1-3 cover the "Setup" stage of the proposal: download v9, duplicate scan, class balance, plus the
format and shortcut checks added after the first run, and the external-dataset check. Section 4 covers
training and evaluation of the baseline CNN. Pretrained models, Grad-CAM and the demo come later.

## 1. Install

    pip install -r requirements.txt

`timm` is for the pretrained models. The Gradio demo needs `pip install gradio` (recent versions need Python 3.10+),
so install it only when the demo stage starts.

## 2. Data

Download **BDNeuro-MRI v9** from Mendeley Data (DOI 10.17632/zwr4ntf94j.9,
https://data.mendeley.com/datasets/zwr4ntf94j/9). `config.yaml` expects:

    data/Brain_Tumor_MRI_Dataset_Final/
        train/<class>/*.jpg
        val/<class>/*.jpg
        test/<class>/*.jpg

Pin v9: the SSRN abstract and the authors' GitHub repo still point to v7.

**External dataset [6]** (DOI 10.17632/gt5t2dycvp.1) goes in `data/external_brain_tumor_mri/` with
its original `train/` and `Test/` folders (class folders `glioma_tumor`, `meningioma_tumor`,
`no_tumor`, `pituitary_tumor`). It has no val folder, so use `list_external` from `common.py`, not
`list_dataset`.

## 3. Checks (run from this folder, in this order)

    python3 scripts/check_splits.py        # counts vs 4,160 / 892 / 889, unreadable files, image modes
    python3 scripts/dup_scan.py            # MD5 + perceptual hash + pixel correlation (ncc), within and across splits
    python3 scripts/view_pairs.py          # side-by-side images of near-duplicate pairs, for review by eye
    python3 scripts/class_balance.py       # class counts, class weights, tumor-positive counts per split
    python3 scripts/metadata_by_class.py   # image mode / size / colour vs class (shortcut risk)
    python3 scripts/build_manifest.py      # outputs/manifest.csv: metadata, whole-image and head-only intensity features, exclusions
    python3 scripts/view_masks.py          # outlines of the head mask on random images: look before trusting the masked rows
    python3 scripts/view_samples.py        # contact sheets of random raw no-tumor and tumor images: compare plane, sequence, borders
    python3 scripts/shortcut_baseline.py   # models that never see anatomy; scored on validation only
    python3 scripts/build_manifest.py --external data/external_brain_tumor_mri     # outputs/manifest_external.csv
    python3 scripts/external_overlap.py    # BDNeuro vs [6]: exact and near-duplicate matches (run before any external scoring)
    python3 scripts/gray_pairs.py          # samples grey-zone pairs (NCC 0.90-0.98) for a visual check
    python3 scripts/view_pairs.py --csv gray_pairs.csv --prefix grey --per-page 6
    python3 scripts/external_baseline.py external_residual_strict.txt   # train on BDNeuro, score [6] (or external_residual.txt)

The baseline reports six feature families. `intensity` uses the whole image (including black
padding and background); `masked` and `masked_norm` use only pixels inside the head mask, computed
on the non-padded area so letterboxing cannot leak in; `geometry` is how much of the frame the head
fills. A big drop from `intensity` to `masked` means the whole-image histogram was mostly reading
padding and frame size. `masked_norm` stays high only if the signal is in the brain pixels themselves.

It prints three tables: four-class and binary results; triage (threshold for the 98% sensitivity
target chosen by 5-fold CV on train, applied once to validation, with an optimistic best-case
column); and a tumor-only three-class table (no-tumor removed) that shows whether format cues
separate the tumor types. Specificity rests on ~118 validation images, so treat it as noisy.

Results go to `outputs/setup/` (and `outputs/manifest.csv`). After changing `exclusions.txt`, rebuild
both manifests and rerun both baselines so every table uses the same data.

## 4. Training and evaluation (baseline CNN)

Run from the project root. Defaults come from `config.yaml` (60 epochs, patience 60 at the time of writing; the proposal says 30 and 7), or pass `--epochs` and `--patience` for a single run. `train.py` never touches the test split.

    # train (CPU: about 4.5 minutes per epoch; a GPU is much faster)
    python3 scripts/train.py                              # every seed in config.yaml, without and with D8; skips existing checkpoints
    python3 scripts/train.py --seed 0 --d8                # one run (any flag switches to single-run mode)
    python3 scripts/train.py --seed 0 --balance-format    # ablation: format-balanced sampling (cnn_seed0_bf.pt)
    python3 scripts/profile_epoch.py                      # time one epoch before a long run
    python3 scripts/view_aug.py                           # preview of the D8 augmentation: outputs/setup/aug_d8.png

    # evaluate: validation, then an external list
    python3 scripts/test.py                               # no arguments: every default checkpoint, on val and then the strict external list
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed0.pt
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed0.pt --external external_residual_strict.txt

    # the sealed test split: ONCE, after everything is frozen, with every seed
    python3 scripts/test.py --ckpt <seed0.pt> <seed1.pt> <seed2.pt> --split test --final

(`cnn_seed{0,1,2}.pt` brace expansion works in Git Bash but not in PowerShell.)

Notes:
- Without `--out` a run writes to `outputs/checkpoints/cnn_seed<N>[_d8][_bf].pt` and replaces whatever is there, so pass a distinct `--out` for experiments. Each run also writes `<out>.log.csv` (one line per epoch), `<out>_val_preds.csv` (validation logits at the best epoch) and, when it finishes, `<out>.done`. In no-flag mode an existing checkpoint is skipped; one without a `.done` file is from an interrupted run, so delete it to retrain.
- On Colab, copy `outputs/checkpoints/` back afterwards, including the `.log.csv` and `.done` files. Logs that are not copied cannot be recovered.
- `train.py` selects the epoch with the best validation macro-F1 and saves the checkpoint with the
  train-set mean and std used for normalization and the augmentation settings it was trained with.
  A checkpoint is only valid with the preprocessing it was trained with: a model trained on raw pixels
  gives nonsense if scored with normalization.
- Augmentation is set in `config.yaml` under `training.augmentation`. Rotation, horizontal flip and
  brightness/contrast jitter apply to all training. `--d8` adds aspect jitter (random crop with a
  ratio range) and a random downscale plus blur, each applied with a probability. The ranges are
  placeholders: judge them with `view_aug.py` and tune on validation only.
- `--patience 7` can stop a run early: validation macro-F1 swings by 10+ points until the learning
  rate falls. Compare runs only after complete schedules.
- `test.py` fits one temperature and the 98%-sensitivity threshold on BDNeuro validation, freezes them,
  then reports accuracy, macro-F1, binary AUC, sensitivity, specificity, four-class and binary ECE, a
  confusion matrix and a bootstrap interval over images (averaged over the checkpoints you pass).
  The test split needs `--split test --final`.
- `--external` takes a list file with one project-relative path per line ([6] reuses file names, so
  use full paths). `test.py` looks for it as given, then in `outputs/setup/`.
- Per-image predictions go to `outputs/eval/<tag>_<checkpoint>_preds.csv`, for error analysis.
- Scratch copies of old code (for example a pre-normalization `train.py`) are for checking old
  checkpoints only; delete them and do not commit them.

### Fine-tuned pretrained models (ResNet50, EfficientNet-B0, ConvNeXt-tiny)

`train_pretrained.py` follows the proposal's two stages: stage 1 trains only the new head (backbone
frozen, BatchNorm in eval mode, lr 1e-3, 5 epochs); stage 2 trains everything with a new AdamW (1-epoch
linear warmup to a peak of 1e-4, cosine decay, up to 25 epochs). Early stopping counts stage-2 epochs
only. Same preprocessing as the baseline (`to_square_gray`), then the grey channel is copied to three and
normalized with ImageNet mean/std. Weights come from timm with pinned tags (`resnet50.tv_in1k`,
`efficientnet_b0.ra_in1k`, `convnext_tiny.fb_in1k`), so the first run needs internet (it downloads them).
Use a GPU (Colab or Kaggle); on CPU these models are very slow. Time one epoch before launching all nine runs.

    python3 scripts/train_pretrained.py                              # every model in config.yaml x every seed; skips existing
    python3 scripts/train_pretrained.py --arch resnet50 --seed 0     # one run (outputs/checkpoints/resnet50_seed0.pt)
    python3 scripts/train_pretrained.py --arch resnet50 --seed 0 --stage1-epochs 1 --stage2-epochs 1   # quick check
    python3 scripts/train_pretrained.py --arch resnet50 --seed 0 --random-init   # control: same schedule, random weights
    python3 scripts/test.py --ckpt outputs/checkpoints/resnet50_seed{0,1,2}.pt   # test.py reads the model type from the checkpoint

`--patience` defaults to the value in `config.yaml` (60, which with 25 stage-2 epochs means early stopping
never triggers); the proposal says 7, so pass `--patience 7` to follow it. Dropout is timm's default (0).

### Error analysis (after `test.py` has scored validation and the strict external list)

    python3 scripts/error_analysis.py      # paired bootstrap no-D8 vs D8; error rate by size bucket, class, mode
    python3 scripts/error_analysis2.py     # non-square tumor confusion tables; CNN vs baseline error overlap

Both read `outputs/eval/*_preds.csv`, so check that the filename pattern at the top of `error_analysis.py`
matches your checkpoint names. They never touch the test split.

## What the first run found (BDNeuro-MRI v9)

- Counts match the published split. No exact (MD5) duplicates. Classes are stratified identically.
- The perceptual hash over-matches on MRI. Of 22 near-duplicate pairs at Hamming distance <= 5,
  four are the same image under two different labels; the rest are different slices. Every pair had
  conflicting labels. A fifth identical image was found through [6]. All 9 images are listed in
  `exclusions.txt` (train 4,152, val 891 after exclusions).
- Image format tracks the label: no_tumor images are rarely 512x512 or grayscale-mode, are mostly odd
  sizes, and include all RGBA and all truly-colour files. Several no_tumor examples in the pair review
  also looked like other modalities or sequences (CT, FLAIR, DWI, gradient-echo style), although the
  dataset page describes the set as T1-weighted contrast-enhanced. This is a visual impression, not a
  radiologist's reading.
- A no-anatomy baseline reaches tumor vs no-tumor AUC 0.995 and about 82% accuracy on tumor type
  (head-pixel features), so any CNN result has to be judged against it.

## What the external-dataset check found (dataset [6])

- 2,363 of [6]'s 3,264 images (72%) match a BDNeuro image (exact hash, or perceptual hash plus pixel
  correlation >= 0.98), across all three BDNeuro splits. So [6] is not an independent test set.
- Two external sets: the residual (no match at NCC >= 0.98, one copy per duplicate group) has 836
  images, and the strict set (no hash-close BDNeuro image, or best NCC < 0.90) has 570, of which 46
  are no_tumor. A visual check of 12 grey-zone pairs found copies with small geometric or intensity
  changes, so the strict set is primary. Neither is a patient-independent test, and no_tumor counts are
  small, so triage specificity needs a wide interval.
- The no-anatomy baseline, trained on BDNeuro, still separates tumor from no-tumor on both sets
  (strict set, masked-pixel features: sensitivity 0.990, specificity 0.848), so the cues are shared
  across the two datasets. The size cue is present in [6] too. Full tables are in `outputs/setup/`.
- One matched pair with conflicting labels is the same image under two labels (`meningioma_train_00040.jpg`
  vs a [6] glioma file); the BDNeuro copy is listed in `exclusions.txt`.
- [6] has its own leakage: 64 duplicate groups span its train and Test folders, and 392 file names
  are reused, so key every [6] record on the full path.
- Image size tracks the label in [6] as well (no_tumor is almost never 512x512).
- Provenance of [6] is not yet verified.

## What the CNN runs found (three seeds, current config)

- With complete 60-epoch schedules (three seeds each), the no-D8 CNN reaches 0.911 four-class
  validation accuracy and the D8 CNN 0.894; the seed spread is about 0.001-0.003. Tumor vs no-tumor
  triage at about 98% sensitivity is level for both (specificity 0.983 and 0.989).
- Both are above the best no-anatomy baseline on tumor type (about 3 and 1 points) and level with it
  on triage. Neither result shows that a CNN reads anatomy.
- On the external strict set D8 is slightly lower (accuracy 0.886 vs 0.899), so it shows no gain
  there; that set shares the size cue and probably patients.
- Seed-0 runs with the earlier, harsher always-on D8 settings are a separate record (D8 0.873, no-D8
  0.914) and are not comparable with these.

## What the non-square tumor analysis found (validation and [6] strict)

- The paired bootstrap confirms the D8 gap: no-D8 minus D8 is +0.015 macro-F1 on validation and +0.019 on
  [6] strict, intervals above 0 (image-sampling noise only; the D8 ranges are untuned).
- Non-square tumor images (16 in validation, 43 in [6]) are the clearest failure: 22-42% of image-seed
  predictions on them are no_tumor, and the no-anatomy baseline does the same. In train, 71% of non-square
  images are no_tumor, so a shortcut learned from the sampling is the leading explanation. A crop test on
  one checkpoint found no effect from black side bars alone. Untested: format-balanced retraining
  (`--balance-format`), Grad-CAM.

## Decisions encoded in config.yaml and the scripts (team to confirm)

- Exclude the 9 images in `exclusions.txt`; keep the authors' split otherwise.
- One preprocessing function for every stage (`common.to_square_gray`): grayscale first, letterbox
  non-square images to a square with black, one bicubic resize.
- Baseline CNN: train-set mean/std normalization (computed in `train.py`), AdamW with weight decay 0.01.
  Pretrained models will use ImageNet mean/std.
- Proposed augmentation to hide format cues (D8): aspect jitter and random downscale-and-blur, off by
  default; ranges are placeholders in `config.yaml`.
- Temperature and the triage threshold are fit on validation for the CNN (the baseline uses CV on
  train).
- Report test metrics by format subgroup (the manifest has the columns for it).

- Default checkpoint names are `cnn_seed<N>.pt` and `cnn_seed<N>_d8.pt`; `train.py` and `test.py` with no
  flags handle every seed in `config.yaml` (D26).
- `--balance-format` (format-balanced sampling, `cnn_seed<N>_bf.pt`) is an ablation, off by default (D27).

## Smoke test without the real data

    python3 scripts/make_synthetic.py /some/scratch/dir --per-class 60 --shortcut
    python3 scripts/build_manifest.py --config /some/scratch/dir/config.yaml
    python3 scripts/shortcut_baseline.py --config /some/scratch/dir/config.yaml

Drop `--shortcut` for a dataset with no planted shortcut (the baseline should hover near chance).
Use `--tumor-shape` to give meningioma and pituitary different shapes (the tumor-only table's
`metadata` row should reach 1.0). Use `--shape-only` to plant a shortcut that exists only in image shape: `metadata` and `intensity`
should reach AUC 1.0 while `geometry`, `masked` and `masked_norm` stay near 0.5.

## Open items (also marked TODO in config.yaml)

- Weight decay (0.01), the baseline normalization and the augmentation ranges are set in `config.yaml`
  as placeholders; confirm them or tune on validation only.
- Seed-0 runs from before commit `7bad794` used the earlier, harsher augmentation; the three-seed runs
  use the current `config.yaml`. Confirm with the team that these are the project's settings.
- Which model and seed(s) the bootstrap CI covers.
- Pretrained models with the two-stage schedule.
- Error analysis on the saved predictions, split by image format.
- Two unconfirmed possible duplicate pairs at the bottom of `exclusions.txt`.
- Independent visual read of the 12 grey-zone pairs.
- Verify the source of [6] on its Mendeley page.
- Non-square tumor images: run `--balance-format`, Grad-CAM on the missed images, and a random contact sheet
  with controls (see `progress.md`, section 3.12).
- Set `training.baseline.max_epochs` and `training.early_stopping.patience` to 60 and 60 before a no-flag run.