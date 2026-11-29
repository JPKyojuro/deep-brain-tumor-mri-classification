# BDNeuro-MRI brain tumor classification

Sections 1-3 cover the "Setup" stage of the proposal: download v9, duplicate scan, class balance, plus the
format and shortcut checks added after the first run. Section 4 covers training and evaluation of the
baseline CNN. Pretrained models, Grad-CAM and the demo come later.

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
    python3 scripts/build_manifest.py --external data/external_brain_tumor_mri     # manifest_external.csv, with flags 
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

Results go to `outputs/setup/` (and `outputs/manifest.csv`).

## What the first run found (BDNeuro-MRI v9)

- Counts match the published split. No exact (MD5) duplicates. Classes are stratified identically.
- The perceptual hash over-matches on MRI. Of 22 near-duplicate pairs at Hamming distance <= 5,
  four are the same image under two different labels (8 images, listed in `exclusions.txt`); the
  rest are different slices. Every pair had conflicting labels.
- Image format tracks the label: no_tumor images are rarely 512x512 or grayscale-mode, are mostly odd
  sizes, and include all RGBA and all truly-colour files. Several no_tumor examples in the pair review
  also looked like other modalities or sequences (CT, FLAIR, DWI, gradient-echo style), although the
  dataset page describes the set as T1-weighted contrast-enhanced. This is a visual impression, not a
  radiologist's reading.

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
  vs a [6] glioma file); the BDNeuro copy is the ninth entry in `exclusions.txt`.
- [6] has its own leakage: 64 duplicate groups span its train and Test folders, and 392 file names
  are reused, so key every [6] record on the full path.
- Image size tracks the label in [6] as well (no_tumor is almost never 512x512).
- Provenance of [6] is not yet verified.

## Decisions encoded in config.yaml (team to confirm)

- Exclude the 9 images in `exclusions.txt`; keep the authors' split otherwise.
- One preprocessing function for every stage (`common.to_square_gray`): grayscale first, letterbox
  non-square images to a square with black, one bicubic resize.
- Proposed augmentation to hide format cues: aspect jitter and random downscale-and-blur.
- Report test metrics by format subgroup (the manifest has the columns for it).

## 4. Training and evaluation (baseline CNN)

Run from the project root. Every default comes from `config.yaml`; the test split is never touched here.

    python3 scripts/train.py --seed 0                     # checkpoint: outputs/checkpoints/cnn_seed0.pt
    python3 scripts/train.py --seed 0 --d8                # same plus the D8 format-cue augmentation (cnn_seed0_d8.pt)
    python3 scripts/profile_epoch.py                      # time one epoch before a long run
    python3 scripts/view_aug.py                           # preview of the D8 augmentation: outputs/setup/aug_d8.png
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed0.pt                 # validation split
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed{0,1,2}.pt --external external_residual_strict.txt
    python3 scripts/test.py --ckpt outputs/checkpoints/cnn_seed{0,1,2}.pt --split test --final   # ONCE, after everything is frozen

`train.py` selects the epoch with the best validation macro-F1, stops after 7 epochs without improvement,
and saves the checkpoint, an epoch log and per-image validation logits. `test.py` fits one temperature
and the 98%-sensitivity threshold on validation, freezes them, then reports accuracy, macro-F1,
sensitivity, specificity, AUC, ECE and a bootstrap CI averaged across the checkpoints you pass.

## Smoke test without the real data

    python3 scripts/make_synthetic.py /some/scratch/dir --per-class 60 --shortcut
    python3 scripts/build_manifest.py --config /some/scratch/dir/config.yaml
    python3 scripts/shortcut_baseline.py --config /some/scratch/dir/config.yaml

Drop `--shortcut` for a dataset with no planted shortcut (the baseline should hover near chance).
Use `--tumor-shape` to give meningioma and pituitary different shapes (the tumor-only table's
`metadata` row should reach 1.0). Use `--shape-only` to plant a shortcut that exists only in image shape: `metadata` and `intensity`
should reach AUC 1.0 while `geometry`, `masked` and `masked_norm` stay near 0.5.

## Open items (also marked TODO in config.yaml)

- Weight decay (0.01), baseline normalization (train mean/std) and the augmentation ranges are set in
  `config.yaml` as placeholders; confirm them or tune on validation only.
- Which model and seed(s) the bootstrap CI covers.
- Two unconfirmed possible duplicate pairs at the bottom of `exclusions.txt`.
- After the ninth exclusion: rebuild both manifests and rerun both baselines, if not already done.
- Independent visual read of the 12 grey-zone pairs.
- Verify the source of [6] on its Mendeley page.
