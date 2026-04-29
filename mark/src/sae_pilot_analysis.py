"""
Pilot analysis of SAE feature recovery on the 100-sample run.

Inputs:
    sae_features_{N}.npz    (with arrays 'orig', 'imp', 'rec')
    results_metrics_{N}.pkl (with dataset, perturbation columns aligned row-wise)

Outputs (printed):
    1. Distribution of active feature counts per condition (gating check)
    2. Per-sentence Jaccard, lost, recovered, contamination, kept-noise (binary)
    3. Per-sentence magnitude-weighted recovery and contamination
    4. Aggregated table by (dataset, perturbation)
    5. Sanity check: J(orig,rec) > J(orig,imp)?
    6. Distribution plots
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ---- config ----
N_SAMPLES = 100
FEATURES_PATH = Path(f"data/sae_features_{N_SAMPLES}_newdata.npz")
METRICS_PATH  = Path(f"data/results_metrics_{N_SAMPLES}_newdata.pkl")
HF_FILTER_PCT = None     # set e.g. 0.5 to filter features active on >50% of sentences

# Active-feature definition: pick one
# "threshold": active iff activation > THRESHOLD_VALUE
# "topk":      active iff among top-K features by activation
ACTIVE_MODE     = "threshold"   # "threshold" | "topk"
THRESHOLD_VALUE = 0.01           # supervisor recommendation: small positive threshold
TOPK            = 100


# ---- load ----
data = np.load(FEATURES_PATH, allow_pickle=True)

def stack_to_2d(arr):
    """Coerce loaded npz entry to a 2D array of shape (n_sentences, n_features)."""
    if arr.dtype == object:
        return np.stack([np.asarray(x) for x in arr])
    return arr

F_o = stack_to_2d(data["orig"])
F_i = stack_to_2d(data["imp"])
F_r = stack_to_2d(data["rec"])

print(f"Loaded feature matrices:")
print(f"  orig: {F_o.shape}, dtype={F_o.dtype}")
print(f"  imp:  {F_i.shape}")
print(f"  rec:  {F_r.shape}")

assert F_o.shape == F_i.shape == F_r.shape, "Mismatched feature shapes"
n_sent, n_feat = F_o.shape

df_meta = pd.read_pickle(METRICS_PATH)
assert len(df_meta) == n_sent, (
    f"Metrics file has {len(df_meta)} rows but features file has {n_sent}."
)


# ---- 1. Distribution check (the gating step) ----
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
    binary = (F > THRESHOLD_VALUE)
    feat_freq = binary.mean(axis=0)
    n_hf = (feat_freq > 0.5).sum()
    print(f"  {name:5s}  {n_hf:5d} features  ({n_hf/n_feat*100:.2f}% of total)")


# optional: filter ultra-high-frequency features
if HF_FILTER_PCT is not None:
    binary_orig = (F_o > THRESHOLD_VALUE)
    feat_freq = binary_orig.mean(axis=0)
    keep_mask = feat_freq <= HF_FILTER_PCT
    print(f"\nFiltering features with freq > {HF_FILTER_PCT}: "
          f"keeping {keep_mask.sum()}/{n_feat}")
    F_o = F_o[:, keep_mask]
    F_i = F_i[:, keep_mask]
    F_r = F_r[:, keep_mask]
    n_feat = F_o.shape[1]


# ---- 2. Binary set metrics ----
print("\n" + "="*60)
print("2. BINARY SET METRICS")
print("="*60)

def to_active(F, mode, threshold, topk):
    """Convert continuous feature matrix to boolean active mask."""
    if mode == "threshold":
        return F > threshold
    elif mode == "topk":
        idx = np.argpartition(-F, kth=topk, axis=1)[:, :topk]
        B = np.zeros_like(F, dtype=bool)
        np.put_along_axis(B, idx, True, axis=1)
        return B
    else:
        raise ValueError(f"Unknown mode {mode}")

print(f"Active-feature mode: {ACTIVE_MODE}")
B_o = to_active(F_o, ACTIVE_MODE, THRESHOLD_VALUE, TOPK)
B_i = to_active(F_i, ACTIVE_MODE, THRESHOLD_VALUE, TOPK)
B_r = to_active(F_r, ACTIVE_MODE, THRESHOLD_VALUE, TOPK)

def jaccard(A, B):
    """Row-wise Jaccard between two boolean matrices."""
    inter = (A & B).sum(axis=1)
    union = (A | B).sum(axis=1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)

J_oi = jaccard(B_o, B_i)
J_or = jaccard(B_o, B_r)
J_ir = jaccard(B_i, B_r)

# lost = active in orig but not in imp
lost_mask  = B_o & ~B_i
n_lost     = lost_mask.sum(axis=1)

# recovered = lost ∩ rec  (binary: feature active again, regardless of magnitude)
recovered_mask = lost_mask & B_r
n_recovered    = recovered_mask.sum(axis=1)
recovery_rate  = np.where(n_lost > 0, n_recovered / np.maximum(n_lost, 1), np.nan)

# noise = active in imp but not in orig
noise_mask = B_i & ~B_o
n_noise    = noise_mask.sum(axis=1)

# kept noise = noise ∩ rec
kept_noise_mask = noise_mask & B_r
n_kept_noise    = kept_noise_mask.sum(axis=1)
kept_noise_rate = np.where(n_noise > 0, n_kept_noise / np.maximum(n_noise, 1), np.nan)


# ---- 3. Magnitude-weighted metrics ----
print("\n" + "="*60)
print("3. MAGNITUDE-WEIGHTED METRICS")
print("="*60)
print("Captures partial recovery: a feature recovered at lower magnitude")
print("counts as partial, not full, recovery.\n")

# Magnitude-weighted recovery (restricted to lost features, capped at orig magnitude)
#   numerator   = sum over lost features of min(F_r[f], F_o[f])
#   denominator = sum over lost features of F_o[f]
# Interpretation: of the activation magnitude that was lost during perturbation,
#                 what fraction came back?
recovered_mag_capped = np.minimum(F_r, F_o) * lost_mask
lost_mag             = F_o * lost_mask

mag_recovery_rate = np.where(
    lost_mag.sum(axis=1) > 0,
    recovered_mag_capped.sum(axis=1) / np.maximum(lost_mag.sum(axis=1), 1e-12),
    np.nan,
)

# Over-recovery: how often does the recovery model activate lost features
# *more strongly* than the original? Tracked as a diagnostic.
#   over_recovery_total_mag = sum over lost features of max(F_r[f] - F_o[f], 0)
# Per-sentence, normalised by the original lost magnitude.
over_recovery_mag = np.maximum(F_r - F_o, 0) * lost_mask
over_recovery_rate = np.where(
    lost_mag.sum(axis=1) > 0,
    over_recovery_mag.sum(axis=1) / np.maximum(lost_mag.sum(axis=1), 1e-12),
    np.nan,
)

# Magnitude-weighted contamination (restricted to noise features, capped at imp magnitude)
#   numerator   = sum over noise features of min(F_r[f], F_i[f])
#   denominator = sum over noise features of F_i[f]
# Interpretation: of the noise magnitude introduced by perturbation, how much persists?
kept_noise_mag_capped = np.minimum(F_r, F_i) * noise_mask
noise_mag             = F_i * noise_mask

mag_contamination_rate = np.where(
    noise_mag.sum(axis=1) > 0,
    kept_noise_mag_capped.sum(axis=1) / np.maximum(noise_mag.sum(axis=1), 1e-12),
    np.nan,
)


# ---- 4. Aggregate table ----
print("\n" + "="*60)
print("4. AGGREGATED METRICS BY (dataset, perturbation)")
print("="*60)

per_sent = pd.DataFrame({
    "dataset":                df_meta["dataset"].values,
    "perturbation":           df_meta["perturbation"].values,

    # Jaccard drift measures
    "J_orig_imp":             J_oi,
    "J_orig_rec":             J_or,
    "J_imp_rec":              J_ir,

    # binary recovery / contamination
    "n_lost":                 n_lost,
    "n_recovered":            n_recovered,
    "recovery_rate":          recovery_rate,
    "n_noise":                n_noise,
    "n_kept_noise":           n_kept_noise,
    "kept_noise_rate":        kept_noise_rate,

    # magnitude-weighted versions
    "mag_recovery_rate":      mag_recovery_rate,
    "mag_contamination_rate": mag_contamination_rate,
    "over_recovery_rate":     over_recovery_rate,

    # active counts (sanity)
    "n_active_orig":          B_o.sum(axis=1),
    "n_active_imp":           B_i.sum(axis=1),
    "n_active_rec":           B_r.sum(axis=1),
})

agg_cols = [
    "J_orig_imp", "J_orig_rec", "J_imp_rec",
    "n_lost", "n_recovered", "recovery_rate",
    "n_noise", "n_kept_noise", "kept_noise_rate",
    "mag_recovery_rate", "mag_contamination_rate", "over_recovery_rate",
]
agg = per_sent.groupby(["dataset", "perturbation"])[agg_cols].mean().round(3)
print(agg.to_string())


# ---- 5. Sanity check ----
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


# ---- 6. Distribution plots ----
import matplotlib.pyplot as plt

per_sent["delta_J"] = per_sent["J_orig_rec"] - per_sent["J_orig_imp"]

datasets = ["bnc_spoken", "gutenberg"]
perts    = ["localShuffle", "partialReverse", "wordHop"]

# 4 rows x 3 cols: each dataset gets a delta_J row and a recovery_rate row
fig, axes = plt.subplots(4, 3, figsize=(13, 14))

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
        rr = sub["recovery_rate"].dropna()
        ax_bot.hist(rr, bins=20, edgecolor="black")
        ax_bot.set_xlabel("recovery rate (binary)")
        ax_bot.set_ylabel("count")

plt.tight_layout()

hf_tag = f"hf{HF_FILTER_PCT}" if HF_FILTER_PCT is not None else "hfNone"
thr_tag = f"thr{THRESHOLD_VALUE}" if ACTIVE_MODE == "threshold" else f"k{TOPK}"
plot_path = f"distributions_{N_SAMPLES}_{ACTIVE_MODE}_{thr_tag}_{hf_tag}.png"
plt.savefig(f"results/{plot_path}", dpi=120)
print(f"\nSaved plot: {plot_path}")
plt.show()


# ---- save per-sentence metrics ----
out_path = Path(f"feature_set_metrics_{N_SAMPLES}_{ACTIVE_MODE}_{thr_tag}_{hf_tag}.csv")
per_sent.to_csv(f"results/{out_path}", index=False)
print(f"\nPer-sentence metrics saved to {out_path}")