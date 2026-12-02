"""scripts/error_analysis3.py: format-balanced (bf) vs no-D8. Validation and strict-external only."""
import glob, re
import numpy as np
import pandas as pd

def norm(p): return p.replace("\\", "/")

old = pd.read_csv("outputs/eval/all_preds_joined.csv")      # from error_analysis.py
meta = old.drop_duplicates(["set", "path"])[["set", "path", "bucket", "is_tumor"]]
keep = ["path", "true", "pred", "set", "seed", "variant"]

parts = [old[old["variant"] == "nod8"][keep]]
for f in sorted(glob.glob("outputs/eval/*_cnn_seed?_bf_preds.csv")):
    name = norm(f).split("/")[-1]
    p = pd.read_csv(f)
    p["path"] = p["path"].map(norm)
    p["set"] = "ext" if name.startswith("external_residual_strict_") else "val"
    p["seed"] = int(re.search(r"seed(\d)", name).group(1))
    p["variant"] = "bf"
    parts.append(p[keep])

df = pd.concat(parts).merge(meta, on=["set", "path"], validate="many_to_one")
df["correct"] = (df["true"] == df["pred"]).astype(int)
df["nt"] = (df["pred"] == "no_tumor").astype(int)
print(df.groupby(["set", "variant"])["seed"].nunique())     # expect 3 seeds in each

def boot(d, col, a="bf", b="nod8", B=2000):
    c = d.groupby(["path", "variant"])[col].mean().unstack()   # seed-averaged, one row per image
    diff = (c[a] - c[b]).to_numpy()
    idx = np.random.default_rng(0).integers(0, len(diff), (B, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
    print(f"  {col}: {a} - {b} = {diff.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  ({len(diff)} images)")

for s in ("val", "ext"):
    d = df[df["set"] == s]
    ns = d[(d["bucket"] == "non-square") & (d["is_tumor"] == 1)]
    print(f"\n{s}: all images")
    boot(d, "correct")
    print(f"{s}: non-square tumors, share of predictions by class")
    print(pd.crosstab(ns["variant"], ns["pred"], normalize="index").round(3))
    boot(ns, "nt")                                          # share called no_tumor
    boot(ns, "correct")

for s in ("val", "ext"):
    ns = df[(df["set"] == s) & (df["bucket"] == "non-square") & (df["is_tumor"] == 1)]
    for v in ("nod8", "bf"):
        d = ns[ns["variant"] == v]
        print(f"\n{s} {v} (rows = true, cols = pred; image-seed pairs)")
        print(pd.crosstab(d["true"], d["pred"]))