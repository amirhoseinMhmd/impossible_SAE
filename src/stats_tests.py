"""Statistical tests for the ACL paper: significance, effect sizes, and
SAE-vs-text-metric correlations, computed from results/N999_mean/dataset.csv.

Per-sentence values are first averaged across the 12 layers (matching the
aggregation used for the violin plots), then tested.
"""
import pandas as pd
import numpy as np
from scipy import stats

CSV = "results/N999_mean/dataset.csv"

df = pd.read_csv(CSV)

def cliffs_delta(a, b):
    """Cliff's delta via Mann-Whitney U relation: d = 2U/(n1*n2) - 1."""
    a, b = np.asarray(a), np.asarray(b)
    u, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    return 2 * u / (len(a) * len(b)) - 1

def boot_ci_median(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    meds = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return np.percentile(meds, [2.5, 97.5])

# ---- per-sentence aggregation across layers ----
sent = (df.groupby(["dataset", "perturbation", "sentence_idx"])
          .agg(recovery_rate=("recovery_rate", "mean"),
               contamination_rate=("contamination_rate", "mean"),
               J_orig_imp=("J_orig_imp", "mean"),
               J_orig_rec=("J_orig_rec", "mean"),
               bleu_rec=("bleu_rec", "first"),
               em_rec=("em_rec", "first"),
               orig_wlen=("orig_wlen", "first"))
          .reset_index())

print("=" * 70)
print("1. MEDIANS + 95% BOOTSTRAP CIs (recovery / contamination rate)")
print("=" * 70)
for (ds, pert), g in sent.groupby(["dataset", "perturbation"]):
    rr = g["recovery_rate"].dropna()
    cr = g["contamination_rate"].dropna()
    ci_r = boot_ci_median(rr); ci_c = boot_ci_median(cr)
    print(f"{ds:12s} {pert:15s} n={len(rr):4d} "
          f"RR med {np.median(rr):.3f} [{ci_r[0]:.3f},{ci_r[1]:.3f}]  "
          f"CR med {np.median(cr):.3f} [{ci_c[0]:.3f},{ci_c[1]:.3f}]")

print()
print("=" * 70)
print("2. DATASET COMPARISONS (Gutenberg vs bnc_spoken), per perturbation")
print("   Mann-Whitney U on per-sentence recovery rate + Cliff's delta")
print("=" * 70)
for pert in sent["perturbation"].unique():
    a = sent[(sent.dataset == "gutenberg") & (sent.perturbation == pert)]["recovery_rate"].dropna()
    b = sent[(sent.dataset == "bnc_spoken") & (sent.perturbation == pert)]["recovery_rate"].dropna()
    if len(a) < 5 or len(b) < 5:
        continue
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    d = cliffs_delta(a, b)
    print(f"{pert:15s} U={u:.0f} p={p:.2e} cliffs_d={d:+.3f} "
          f"(gut med {np.median(a):.2f} vs bnc med {np.median(b):.2f})")

print()
print("=" * 70)
print("3. ADJACENT-PERTURBATION COMPARISONS (locality gradient), per dataset")
print("=" * 70)
order = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]
for ds in ["bnc_spoken", "gutenberg"]:
    for p1, p2 in zip(order, order[1:]):
        a = sent[(sent.dataset == ds) & (sent.perturbation == p1)]["recovery_rate"].dropna()
        b = sent[(sent.dataset == ds) & (sent.perturbation == p2)]["recovery_rate"].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        d = cliffs_delta(a, b)
        print(f"{ds:12s} {p1:>14s} vs {p2:<14s} p={p:.2e} cliffs_d={d:+.3f}")

print()
print("=" * 70)
print("4. SAE <-> TEXT-METRIC CORRELATION (per-sentence Spearman)")
print("=" * 70)
rows = []
for (ds, pert), g in sent.groupby(["dataset", "perturbation"]):
    g = g.dropna(subset=["recovery_rate", "bleu_rec"])
    if len(g) < 30:
        continue
    r1, p1 = stats.spearmanr(g["recovery_rate"], g["bleu_rec"])
    r2, p2 = stats.spearmanr(g["J_orig_rec"], g["bleu_rec"])
    rows.append((ds, pert, len(g), r1, p1, r2, p2))
    print(f"{ds:12s} {pert:15s} n={len(g):4d} "
          f"rho(RR,BLEU)={r1:+.3f} (p={p1:.1e})  rho(J(O,R),BLEU)={r2:+.3f} (p={p2:.1e})")
# pooled within-condition (z-transformed average not appropriate for rho; report pooled too)
g = sent.dropna(subset=["recovery_rate", "bleu_rec"])
r, p = stats.spearmanr(g["recovery_rate"], g["bleu_rec"])
r2, p2 = stats.spearmanr(g["J_orig_rec"], g["bleu_rec"])
print(f"{'POOLED':12s} {'all':15s} n={len(g):4d} rho(RR,BLEU)={r:+.3f} (p={p:.1e})  "
      f"rho(J(O,R),BLEU)={r2:+.3f} (p={p2:.1e})")

print()
print("=" * 70)
print("5. SENTENCE LENGTH vs RECOVERY RATE (Spearman), per condition")
print("=" * 70)
for (ds, pert), g in sent.groupby(["dataset", "perturbation"]):
    g = g.dropna(subset=["recovery_rate", "orig_wlen"])
    if len(g) < 30:
        continue
    r, p = stats.spearmanr(g["orig_wlen"], g["recovery_rate"])
    print(f"{ds:12s} {pert:15s} n={len(g):4d} rho={r:+.3f} p={p:.1e}")

print()
print("=" * 70)
print("6. RECOVERY EFFECT: J(O,R) vs J(O,I) (Wilcoxon signed-rank, per condition)")
print("=" * 70)
for (ds, pert), g in sent.groupby(["dataset", "perturbation"]):
    g = g.dropna(subset=["J_orig_imp", "J_orig_rec"])
    w, p = stats.wilcoxon(g["J_orig_rec"], g["J_orig_imp"])
    delta = (g["J_orig_rec"] - g["J_orig_imp"]).median()
    print(f"{ds:12s} {pert:15s} n={len(g):4d} median dJ={delta:+.3f} p={p:.1e}")
