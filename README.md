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

Run from the project root. Defaults come from `config.yaml` (30 epochs, patience 7), so pass
`--epochs` and `--patience` for a full schedule. `train.py` never touches the test split.

    # train (CPU: about 4.5 minutes per epoch; a GPU is much faster)
    python3 scripts/train.py --seed 0 --epochs 60 --patience 60 --out outputs/checkpoints/cnn_seed0_nod8_e60.pt
    python3 scripts/train.py --seed 0 --d8 --epochs 60 --patience 60 --out outputs/checkpoints/cnn_seed0_d8_e60.pt
    python3 scripts/profile_epoch.py                      # time one epoch before a long run
    python3 scripts/view_aug.py                           # preview of the D8 augmentation: outputs/setup/aug_d8.png

    # evaluate: validation, then an external list
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed0_nod8_e60.pt
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed0_nod8_e60.pt --external external_residual_strict.txt

    # the sealed test split: ONCE, after everything is frozen, with every seed
    python3 scripts/test.py --ckpt <seed0.pt> <seed1.pt> <seed2.pt> --split test --final

(`cnn_seed{0,1,2}.pt` brace expansion works in Git Bash but not in PowerShell.)

Notes:
- **Always pass a distinct `--out`.** Without it a run writes to `outputs/checkpoints/cnn_seed<N>[_d8].pt`
  and replaces whatever is there. Each run also writes `<out>.log.csv` (one line per epoch) and
  `<out>_val_preds.csv` (validation logits at the best epoch).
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

## What the CNN runs found (seed 0, single seed each)

- With complete 60-epoch schedules, the no-D8 CNN reaches 0.914 four-class validation accuracy and the
  D8 CNN 0.873. On tumor vs no-tumor triage at about 98% sensitivity, specificity is 0.992 vs 0.754.
- The no-D8 CNN is about 3 points above the best no-anatomy baseline on tumor type and level with it
  on triage. Neither result shows that a CNN reads anatomy.
- Earlier runs (30 epochs, early-stopped or interrupted ones) are undertrained or incomplete and are
  not comparable; compare only complete schedules.
- These runs predate the current augmentation settings in `config.yaml` (see the open items).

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
- The first seed-0 runs were trained with the constants then in `train.py` (D8 always applied, no
  brightness/contrast jitter). `config.yaml` now makes D8 probabilistic and adds brightness/contrast
  jitter to all training. Check which version each checkpoint used, and rerun seed 0 for both variants
  under the current config (or restore the old behavior) before adding seeds 1 and 2.
- Which model and seed(s) the bootstrap CI covers.
- Seeds 1 and 2 for both variants; pretrained models with the two-stage schedule.
- Error analysis on the saved predictions, split by image format.
- Two unconfirmed possible duplicate pairs at the bottom of `exclusions.txt`.
- Independent visual read of the 12 grey-zone pairs.
- Verify the source of [6] on its Mendeley page.