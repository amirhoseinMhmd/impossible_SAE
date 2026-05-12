"""
SAE feature recovery analysis.

Reads the npz and surface CSV produced by the pipeline and computes set-based
feature metrics, Jaccard similarities, magnitude-weighted metrics, L2 distances,
SAE-vs-surface correlations, and distribution plots.

Run from the repo root:
    python src/analysis.py --layer 6
    python src/analysis.py --layer 6 --n 1000
"""

import argparse
import sys

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

# ── CLI args ────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Analyse SAE feature recovery for one layer.")
parser.add_argument("--layer",    type=int,   default=6,    help="SAE layer to analyse (default: 6)")
parser.add_argument("--n",        type=int,   default=1000, help="N_SAMPLES used when running the pipeline (default: 1000)")
parser.add_argument("--pooling",  type=str,   default="mean", help="Pooling strategy used (default: mean)")
parser.add_argument("--hf-filter", type=float, default=None,
                    help="Filter features active on > this fraction of sentences (e.g. 0.5)")
parser.add_argument("--mode",     choices=["threshold", "topk"], default="threshold",
                    help="Active-feature mode (default: threshold)")
parser.add_argument("--threshold", type=float, default=0.01, help="Threshold value (default: 0.01)")
parser.add_argument("--topk",      type=int,   default=100,  help="Top-k value (default: 100)")
args = parser.parse_args()

LAYER           = args.layer
N_SAMPLES       = args.n
POOLING         = args.pooling
HF_FILTER_PCT   = args.hf_filter
ACTIVE_MODE     = args.mode
THRESHOLD_VALUE = args.threshold
TOPK            = args.topk

RUN_DIR       = Path(f"results/N{N_SAMPLES}_{POOLING}")
FEATURES_PATH = RUN_DIR / "features" / f"L{LAYER}.npz"
SURFACE_PATH  = RUN_DIR / "surface.csv"
ANALYSIS_DIR  = RUN_DIR / "analysis" / f"L{LAYER}"

print(f"Layer {LAYER} | N={N_SAMPLES} | pooling={POOLING} | mode={ACTIVE_MODE}")
print(f"  run dir:  {RUN_DIR}")
print(f"  features: {FEATURES_PATH}")
print(f"  surface:  {SURFACE_PATH}")
print(f"  analysis: {ANALYSIS_DIR}")

for p in [FEATURES_PATH, SURFACE_PATH]:
    if not p.exists():
        print(f"\nError: file not found: {p}")
        print(f"Run the pipeline first:  python src/run.py --layers {LAYER}")
        sys.exit(1)

import os
os.makedirs(ANALYSIS_DIR, exist_ok=True)

# ── load ────────────────────────────────────────────────────────────────────
data = np.load(FEATURES_PATH, allow_pickle=True)

def stack_to_2d(arr):
    """Coerce loaded npz entry to a 2D array of shape (n_sentences, n_features)."""
    if arr.dtype == object:
        return np.stack([np.asarray(x) for x in arr])
    return arr

F_o = stack_to_2d(data["orig"])
F_i = stack_to_2d(data["imp"])
F_r = stack_to_2d(data["rec"])

print("\nLoaded feature matrices:")
print(f"  orig: {F_o.shape}, dtype={F_o.dtype}")
print(f"  imp:  {F_i.shape}")
print(f"  rec:  {F_r.shape}")

assert F_o.shape == F_i.shape == F_r.shape, "Mismatched feature shapes"
n_sent, n_feat = F_o.shape

df_meta = pd.read_csv(SURFACE_PATH)
assert len(df_meta) == n_sent, (
    f"Surface file has {len(df_meta)} rows but features file has {n_sent}.\n"
    "Ensure both files are from the same pipeline run."
)


# ---- 1. Distribution check -----------------------------------------------
print("\n" + "="*60)
print("1. DISTRIBUTION OF ACTIVE FEATURE COUNTS")
print("="*60)
print(f"Threshold: activation > {THRESHOLD_VALUE}\n")

for name, F in [("orig", F_o), ("imp", F_i), ("rec", F_r)]:
    counts = (F > THRESHOLD_VALUE).sum(axis=1)
    pct = counts / n_feat * 100
    print(f"  {name:5s}  mean={counts.mean():7.1f}  "
          f"median={np.median(counts):7.0f}  "
          f"min={counts.min():4.0f}  max={counts.max():5.0f}  "
          f"({pct.mean():.1f}% of {n_feat} features active on average)")

print("\nUltra-high-frequency features (active on >50% of sentences):")
for name, F in [("orig", F_o), ("imp", F_i), ("rec", F_r)]:
    feat_freq = (F > THRESHOLD_VALUE).mean(axis=0)
    n_hf = (feat_freq > 0.5).sum()
    print(f"  {name:5s}  {n_hf:5d} features  ({n_hf/n_feat*100:.2f}% of total)")

# Optional: filter ultra-high-frequency features
if HF_FILTER_PCT is not None:
    feat_freq = (F_o > THRESHOLD_VALUE).mean(axis=0)
    keep_mask = feat_freq <= HF_FILTER_PCT
    print(f"\nFiltering features with freq > {HF_FILTER_PCT}: "
          f"keeping {keep_mask.sum()}/{n_feat}")
    F_o = F_o[:, keep_mask]
    F_i = F_i[:, keep_mask]
    F_r = F_r[:, keep_mask]
    n_feat = F_o.shape[1]


# ---- 2. Binary set metrics -----------------------------------------------
print("\n" + "="*60)
print("2. BINARY SET METRICS")
print("="*60)

def to_active(F, mode, threshold, topk):
    if mode == "threshold":
        return F > threshold
    elif mode == "topk":
        idx = np.argpartition(-F, kth=topk, axis=1)[:, :topk]
        B = np.zeros_like(F, dtype=bool)
        np.put_along_axis(B, idx, True, axis=1)
        return B
    raise ValueError(f"Unknown mode {mode}")

print(f"Active-feature mode: {ACTIVE_MODE}")
B_o = to_active(F_o, ACTIVE_MODE, THRESHOLD_VALUE, TOPK)
B_i = to_active(F_i, ACTIVE_MODE, THRESHOLD_VALUE, TOPK)
B_r = to_active(F_r, ACTIVE_MODE, THRESHOLD_VALUE, TOPK)

def jaccard(A, B):
    inter = (A & B).sum(axis=1)
    union = (A | B).sum(axis=1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)

J_oi = jaccard(B_o, B_i)
J_or = jaccard(B_o, B_r)
J_ir = jaccard(B_i, B_r)

lost_mask      = B_o & ~B_i
n_lost         = lost_mask.sum(axis=1)
recovered_mask = lost_mask & B_r
n_recovered    = recovered_mask.sum(axis=1)
recovery_rate  = np.where(n_lost > 0, n_recovered / np.maximum(n_lost, 1), np.nan)

noise_mask      = B_i & ~B_o
n_noise         = noise_mask.sum(axis=1)
kept_noise_mask = noise_mask & B_r
n_kept_noise    = kept_noise_mask.sum(axis=1)
kept_noise_rate = np.where(n_noise > 0, n_kept_noise / np.maximum(n_noise, 1), np.nan)


# ---- 3. Magnitude-weighted metrics ---------------------------------------
print("\n" + "="*60)
print("3. MAGNITUDE-WEIGHTED METRICS")
print("="*60)

recovered_mag_capped = np.minimum(F_r, F_o) * lost_mask
lost_mag             = F_o * lost_mask

mag_recovery_rate = np.where(
    lost_mag.sum(axis=1) > 0,
    recovered_mag_capped.sum(axis=1) / np.maximum(lost_mag.sum(axis=1), 1e-12),
    np.nan,
)

over_recovery_mag  = np.maximum(F_r - F_o, 0) * lost_mask
over_recovery_rate = np.where(
    lost_mag.sum(axis=1) > 0,
    over_recovery_mag.sum(axis=1) / np.maximum(lost_mag.sum(axis=1), 1e-12),
    np.nan,
)

kept_noise_mag_capped  = np.minimum(F_r, F_i) * noise_mask
noise_mag              = F_i * noise_mask

mag_contamination_rate = np.where(
    noise_mag.sum(axis=1) > 0,
    kept_noise_mag_capped.sum(axis=1) / np.maximum(noise_mag.sum(axis=1), 1e-12),
    np.nan,
)


# ---- 4. Build per-sentence DataFrame -------------------------------------
def mag_jaccard(A, B):
    num = np.minimum(A, B).sum(axis=1)
    den = np.maximum(A, B).sum(axis=1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 1.0)

mag_J_oi = mag_jaccard(F_o, F_i)
mag_J_or = mag_jaccard(F_o, F_r)

per_sent = pd.DataFrame({
    "dataset":                df_meta["dataset"].values,
    "perturbation":           df_meta["perturbation"].values,

    "J_orig_imp":             J_oi,
    "J_orig_rec":             J_or,
    "J_imp_rec":              J_ir,

    "n_lost":                 n_lost,
    "n_recovered":            n_recovered,
    "recovery_rate":          recovery_rate,
    "n_noise":                n_noise,
    "n_kept_noise":           n_kept_noise,
    "kept_noise_rate":        kept_noise_rate,

    "mag_recovery_rate":      mag_recovery_rate,
    "mag_contamination_rate": mag_contamination_rate,
    "over_recovery_rate":     over_recovery_rate,

    "n_active_orig":          B_o.sum(axis=1),
    "n_active_imp":           B_i.sum(axis=1),
    "n_active_rec":           B_r.sum(axis=1),

    "l2_orig_imp":            np.linalg.norm(F_o - F_i, axis=1),
    "l2_orig_rec":            np.linalg.norm(F_o - F_r, axis=1),

    "mag_J_orig_imp":         mag_J_oi,
    "mag_J_orig_rec":         mag_J_or,
    "mag_delta_J":            mag_J_or - mag_J_oi,
})

assert (df_meta["dataset"].values == per_sent["dataset"].values).all() and \
       (df_meta["perturbation"].values == per_sent["perturbation"].values).all(), \
    "Surface CSV and npz row order do not match — ensure both files are from the same pipeline run."

for col in ["bleu_rec", "bert_f1_rec", "dep_f1_rec"]:
    per_sent[col] = df_meta[col].values


# ---- 4a. Aggregate table -------------------------------------------------
print("\n" + "="*60)
print("4. AGGREGATED METRICS BY (dataset, perturbation)")
print("="*60)

agg_cols = [
    "J_orig_imp", "J_orig_rec", "J_imp_rec",
    "n_lost", "n_recovered", "recovery_rate",
    "n_noise", "n_kept_noise", "kept_noise_rate",
    "mag_recovery_rate", "mag_contamination_rate", "over_recovery_rate",
    "l2_orig_imp", "l2_orig_rec",
    "mag_J_orig_imp", "mag_J_orig_rec", "mag_delta_J",
]
agg = per_sent.groupby(["dataset", "perturbation"])[agg_cols].mean().round(3)
print(agg.to_string())


# ---- 4b. N_LOST = 0 transparency report ----------------------------------
print("\n" + "="*60)
print("4b. N_LOST = 0 SENTENCES (excluded from recovery rate mean)")
print("="*60)

zero_lost       = per_sent[per_sent["n_lost"] == 0]
total_per_group = per_sent.groupby(["dataset", "perturbation"]).size().rename("n_total")
zero_per_group  = zero_lost.groupby(["dataset", "perturbation"]).size().rename("n_zero_lost")

report = total_per_group.to_frame().join(zero_per_group, how="left").fillna(0)
report["n_zero_lost"]    = report["n_zero_lost"].astype(int)
report["pct_zero_lost"]  = (report["n_zero_lost"] / report["n_total"] * 100).round(1)
report["n_contributing"] = report["n_total"] - report["n_zero_lost"]
print(report.to_string())


# ---- 4c. SAE vs surface metric correlations ------------------------------
print("\n" + "="*60)
print("4c. SAE VS SURFACE METRIC CORRELATIONS (Spearman)")
print("="*60)
print("Low correlation = SAE metrics capture information surface metrics miss.\n")

corr_pairs = [
    ("recovery_rate", "bleu_rec"),
    ("recovery_rate", "bert_f1_rec"),
    ("recovery_rate", "dep_f1_rec"),
    ("J_orig_rec",    "bleu_rec"),
    ("J_orig_rec",    "bert_f1_rec"),
    ("J_orig_rec",    "dep_f1_rec"),
]

corr_rows = []
for (ds, pert), group in per_sent.groupby(["dataset", "perturbation"]):
    for sae_col, surf_col in corr_pairs:
        valid = group[[sae_col, surf_col]].dropna()
        if len(valid) < 3:
            rho, pval = np.nan, np.nan
        else:
            rho, pval = spearmanr(valid[sae_col], valid[surf_col])
        corr_rows.append({
            "dataset": ds, "perturbation": pert,
            "sae_metric": sae_col, "surface_metric": surf_col,
            "spearman_r": round(rho, 3),
            "p_value": round(pval, 4) if not np.isnan(pval) else np.nan,
        })

corr_df = pd.DataFrame(corr_rows)
print(corr_df.to_string(index=False))


# ---- 5. Sanity check -----------------------------------------------------
print("\n" + "="*60)
print("5. SANITY CHECK: J(orig, rec) > J(orig, imp)?")
print("="*60)

check = per_sent.groupby(["dataset", "perturbation"]).apply(
    lambda g: pd.Series({
        "J_orig_imp": g["J_orig_imp"].mean(),
        "J_orig_rec": g["J_orig_rec"].mean(),
        "delta":      g["J_orig_rec"].mean() - g["J_orig_imp"].mean(),
        "passed":     "PASS" if g["J_orig_rec"].mean() > g["J_orig_imp"].mean() else "FAIL",
    }),
    include_groups=False,
).round(3)
print(check.to_string())


# ---- 6. Distribution plots -----------------------------------------------
import matplotlib.pyplot as plt

per_sent["delta_J"] = per_sent["J_orig_rec"] - per_sent["J_orig_imp"]

datasets = ["bnc_spoken", "gutenberg"]
perts    = ["localShuffle", "partialReverse", "wordHop"]

fig, axes = plt.subplots(4, 3, figsize=(13, 14))
fig.suptitle(f"Layer {LAYER} | {POOLING} pooling | N={N_SAMPLES}", fontsize=13)

for col, pt in enumerate(perts):
    for ds_idx, ds in enumerate(datasets):
        sub = per_sent[(per_sent.dataset == ds) & (per_sent.perturbation == pt)]

        ax_top = axes[ds_idx * 2, col]
        ax_top.hist(sub["delta_J"], bins=20, edgecolor="black")
        ax_top.axvline(0, color="red", linestyle="--", linewidth=1)
        ax_top.set_title(f"{ds} / {pt}")
        ax_top.set_xlabel("J(orig,rec) - J(orig,imp)")
        ax_top.set_ylabel("count")

        ax_bot = axes[ds_idx * 2 + 1, col]
        ax_bot.hist(sub["recovery_rate"].dropna(), bins=20, edgecolor="black")
        ax_bot.set_xlabel("recovery rate (binary)")
        ax_bot.set_ylabel("count")

plt.tight_layout()

hf_tag  = f"hf{HF_FILTER_PCT}" if HF_FILTER_PCT is not None else "hfNone"
thr_tag = f"thr{THRESHOLD_VALUE}" if ACTIVE_MODE == "threshold" else f"k{TOPK}"
tag     = f"{ACTIVE_MODE}_{thr_tag}_{hf_tag}"

plot_path = ANALYSIS_DIR / f"distributions_{tag}.png"
plt.savefig(plot_path, dpi=120)
print(f"\nSaved plot: {plot_path}")
plt.show()


# ---- save per-sentence metrics -------------------------------------------
out_path = ANALYSIS_DIR / f"metrics_{tag}.csv"
per_sent.to_csv(out_path, index=False)
print(f"Per-sentence metrics saved to {out_path}")
