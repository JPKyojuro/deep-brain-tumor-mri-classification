"""Paired no-D8 vs D8 comparison and error breakdown by image format.
Validation and strict-external predictions only. Never touches the test split."""
import glob, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import load_config

B = 2000                                   # bootstrap resamples
pd.set_option("display.width", 160)

def norm(p): return p.replace("\\", "/")

# ---------- 1. join predictions to manifests ----------
manifests = {"val": pd.read_csv("outputs/manifest.csv"),
             "ext": pd.read_csv("outputs/manifest_external.csv")}
for m in manifests.values():
    m["path"] = m["path"].map(norm)


seeds = load_config()["seeds"]

# Accepted names: cnn_seed<N>[_d8] (train.py defaults) and cnn_seed<N>_{nod8,d8}[_e60] (renamed runs).
# Anything else (_newconfig, _e30, _bf, ...) is skipped.
pat = re.compile(r"^(val|external_residual_strict)_cnn_seed(\d+)(?:_(nod8|d8))?(?:_e60)?_preds\.csv$")
parts = []
seen = {}                                  # (set, seed, variant) -> file name
for f in sorted(glob.glob("outputs/eval/*_preds.csv")):
    name = norm(f).split("/")[-1]
    m = pat.match(name)
    if not m:
        continue
    which = "val" if m.group(1) == "val" else "ext"
    seed, variant = int(m.group(2)), (m.group(3) or "nod8")
    if seed not in seeds:
        continue
    key = (which, seed, variant)
    if key in seen:                        # two files for one run would count it twice
        raise SystemExit(f"two prediction files for set={which} seed={seed} variant={variant}: "
                         f"{seen[key]} and {name}. Move one out of outputs/eval.")
    seen[key] = name
    p = pd.read_csv(f)
    p["path"] = p["path"].map(norm)
    assert p["path"].str.contains("external_brain_tumor_mri").all() == (which == "ext"), name
    j = p.merge(manifests[which], on="path", how="left",
                indicator=True, validate="one_to_one")
    j["seed"], j["variant"], j["set"] = seed, variant, which
    j["correct"] = (j["true"] == j["pred"]).astype(int)
    parts.append(j)

df = pd.concat(parts, ignore_index=True)
assert set(df["seed"]) == set(seeds), f"seeds found {sorted(set(df['seed']))}, config has {seeds}"
assert len(seen) == 4 * len(seeds), f"expected {4 * len(seeds)} runs (val/ext x no-D8/D8 x seeds), found {sorted(seen)}"

# checks: expect 12 groups, 891 val / 570 ext rows each, 0 unmatched
print(df.groupby(["set", "variant", "seed"]).agg(
    n=("path", "size"), acc=("correct", "mean"),
    unmatched=("_merge", lambda s: (s != "both").sum())).round(3))
assert (df["_merge"] == "both").all(), "unmatched paths: compare slashes and prefixes"
assert (df["true"] == df["cls"]).all(), "true != cls: the join paired the wrong rows"
assert df["excluded"].sum() == 0, "an excluded image was scored"
df = df.drop(columns="_merge")
print("\nbucket values:\n", df.groupby("set")["bucket"].value_counts())

# ---------- 2. one row per image: error rate averaged over seeds ----------
df["err"] = 1 - df["correct"]
err = df.groupby(["set", "path", "variant"])["err"].mean().unstack("variant")
meta = df.drop_duplicates(["set", "path"]).set_index(["set", "path"])[
    ["true", "bucket", "mode", "width", "height"]]
img = meta.join(err).reset_index()
assert img[["nod8", "d8"]].notna().all().all(), "variants cover different images"
img["d"] = img["d8"] - img["nod8"]         # positive = D8 makes more errors

def boot_mean(d, B=B, seed=0):
    d = np.asarray(d, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return d.mean(), lo, hi

# ---------- 3. paired bootstrap: accuracy and macro-F1 ----------
def paired_f1_bootstrap(s, B=B, seed=0):
    sub = df[df["set"] == s]
    pred = sub.set_index(["path", "variant", "seed"])["pred"].unstack(["variant", "seed"])
    y = sub.drop_duplicates("path").set_index("path")["true"].reindex(pred.index).to_numpy()
    P = {v: pred[v].to_numpy() for v in ("nod8", "d8")}   # n_images x n_seeds
    n, k = len(y), P["d8"].shape[1]

    def score(idx):                                        # seed-averaged (D14)
        out = {}
        for v in P:
            out[v] = (np.mean([(P[v][idx, i] == y[idx]).mean() for i in range(k)]),
                      np.mean([f1_score(y[idx], P[v][idx, i], average="macro") for i in range(k)]))
        return np.array(out["nod8"]) - np.array(out["d8"])

    point = score(np.arange(n))
    rng = np.random.default_rng(seed)
    diffs = np.array([score(rng.integers(0, n, n)) for _ in range(B)])  # same indices for both
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    print(f"\nPaired bootstrap, {s} ({B} resamples), no-D8 minus D8")
    for i, nm in enumerate(["accuracy", "macro-F1"]):
        print(f"  {nm}: {point[i]:+.3f}  95% CI [{lo[i]:+.3f}, {hi[i]:+.3f}]")

for s in ("val", "ext"):
    paired_f1_bootstrap(s)

# ---------- 4. error rate by format, with a paired CI on the difference ----------
def table(s, by):
    rows = []
    for key, g in img[img["set"] == s].groupby(by):
        mean, lo, hi = boot_mean(g["d"])
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))),
                     "n": len(g), "err_nod8": g["nod8"].mean(), "err_d8": g["d8"].mean(),
                     "d8_minus_nod8": mean, "ci_lo": lo, "ci_hi": hi})
    print(f"\n{s}: error rate by {by}  (n < 30: do not read)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

for s in ("val", "ext"):
    table(s, ["bucket"])
    table(s, ["true"])
    table(s, ["true", "bucket"])
table("val", ["mode"])                     # [6] is all RGB

df.to_csv("outputs/eval/all_preds_joined.csv", index=False)
img.to_csv("outputs/eval/per_image_errors.csv", index=False)
print("\nwrote outputs/eval/all_preds_joined.csv and per_image_errors.csv")