"""scripts/error_analysis2.py: non-square tumor errors, and CNN vs baseline error overlap.
Validation and strict-external only. Run after error_analysis.py."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

def norm(p): return p.replace("\\", "/")

df  = pd.read_csv("outputs/eval/all_preds_joined.csv")   # one row per image x variant x seed
img = pd.read_csv("outputs/eval/per_image_errors.csv")   # one row per image, error rates

# ---------- 1. what are the non-square tumor errors? ----------
# counts are image-seed pairs, so divide by 3 for images
for s in ("val", "ext"):
    for v in ("nod8", "d8"):
        sub = df[(df["set"] == s) & (df["variant"] == v)
                 & (df["bucket"] == "non-square") & (df["is_tumor"] == 1)]
        print(f"\n{s} {v}: non-square tumor images, rows = true, cols = pred")
        print(pd.crosstab(sub["true"], sub["pred"]))

# ---------- 2. stand-in baseline, validation only ----------
man = pd.read_csv("outputs/manifest.csv")
man["path"] = man["path"].map(norm)
man = man[man["excluded"] == 0].copy()
man["mode_code"] = man["mode"].astype("category").cat.codes
drop = ["path", "split", "cls", "label", "is_tumor", "excluded", "bucket", "mode"]
feats = [c for c in man.columns if c not in drop]

train, val = man[man["split"] == "train"], man[man["split"] == "val"].copy()
clf = HistGradientBoostingClassifier(random_state=0).fit(train[feats], train["cls"])
val["base_pred"] = clf.predict(val[feats])
val["base_wrong"] = (val["base_pred"] != val["cls"]).astype(int)
print(f"\nstand-in baseline val accuracy: {1 - val['base_wrong'].mean():.3f}  (real 'all': 0.881)")

# ---------- 3. do the CNNs and the baseline fail on the same images? ----------
v = img[img["set"] == "val"].merge(val[["path", "base_wrong"]], on="path", validate="one_to_one")
v["nod8_wrong"] = (v["nod8"] > 0.5).astype(int)           # wrong in at least 2 of 3 seeds
v["d8_wrong"] = (v["d8"] > 0.5).astype(int)
for c in ("nod8_wrong", "d8_wrong"):
    print(f"\nbaseline wrong (rows) vs {c} (cols), all val images")
    print(pd.crosstab(v["base_wrong"], v[c]))
ns = v[(v["bucket"] == "non-square") & (v["true"] != "no_tumor")]
print(f"\nnon-square tumors (n={len(ns)}): share wrong")
print(ns[["base_wrong", "nod8_wrong", "d8_wrong"]].mean().round(3))


import csv
import numpy as np
from shortcut_baseline import vec, fit_weighted      # real baseline code; main() is guarded

with open("outputs/manifest.csv", newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["excluded"] == "0" and r["split"] != "test"]
train = [r for r in rows if r["split"] == "train"]
val = [r for r in rows if r["split"] == "val"]
name_of = {int(r["label"]): r["cls"] for r in rows}

X_tr = np.array([vec(r, "all") for r in train]); y_tr = np.array([int(r["label"]) for r in train])
X_va = np.array([vec(r, "all") for r in val])
model = fit_weighted(X_tr, y_tr, len(name_of))
pred = model.classes_[model.predict_proba(X_va).argmax(1)]

base = pd.DataFrame({"path": [norm(r["path"]) for r in val],
                     "cls": [r["cls"] for r in val],
                     "base_pred": [name_of[p] for p in pred]})
base["base_wrong"] = (base["base_pred"] != base["cls"]).astype(int)
print(f"baseline 'all' val accuracy: {1 - base['base_wrong'].mean():.3f}  (expect 0.881)")