"""
plot.py — generate all thesis figures from dataset.csv

Reads:  results/N{n}_{pooling}/dataset.csv
Writes: results/N{n}_{pooling}/figures/

Usage (from repo root):
    python src/plot.py                 # uses config defaults
    python src/plot.py --layer 6      # focal layer for per-layer figures
    python src/plot.py --no-show      # save only, don't display
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--layer",   type=int, default=None,
                    help="Focal layer for per-layer figures (heatmap, violin, scatter). "
                         "Defaults to the median available layer.")
parser.add_argument("--no-show", action="store_true",
                    help="Save figures without displaying them.")
args = parser.parse_args()

DATASET_PATH = Path(RESULTS_DIR) / "dataset.csv"
FIGURES_DIR  = Path(RESULTS_DIR) / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

if not DATASET_PATH.exists():
    print(f"Error: dataset not found at {DATASET_PATH}")
    print("Run build_dataset.py first.")
    sys.exit(1)

df = pd.read_csv(DATASET_PATH)
available_layers = sorted(df["layer"].unique().tolist())
focal_layer = args.layer if args.layer is not None else available_layers[len(available_layers) // 2]

DATASETS      = sorted(df["dataset"].unique().tolist())
PERTURBATIONS = ["partialReverse", "localShuffle", "wordHop"]   # fixed display order
# keep only perturbations that are actually in the data
PERTURBATIONS = [p for p in PERTURBATIONS if p in df["perturbation"].unique()]

print(f"Dataset      : {DATASET_PATH}  ({len(df)} rows)")
print(f"Layers       : {available_layers}")
print(f"Focal layer  : {focal_layer}")
print(f"Figures dir  : {FIGURES_DIR}\n")

# ── display helpers ───────────────────────────────────────────────────────────

PERT_PALETTE = {
    "partialReverse": "#4C72B0",
    "localShuffle":   "#DD8452",
    "wordHop":        "#55A868",
}
DATASET_LABELS = {
    "gutenberg":  "Gutenberg",
    "bnc_spoken": "BNC Spoken",
}
PERT_LABELS = {
    "partialReverse": "Partial Reverse",
    "localShuffle":   "Local Shuffle",
    "wordHop":        "Word Hop",
}


def savefig(name: str):
    path = FIGURES_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path.name}")
    if not args.no_show:
        plt.show()
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# TABLE — replication comparison
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("REPLICATION TABLE")
print("=" * 60)

# Paper values from Mohammadi et al. (2025).
# Fill in from Table 1 of the paper.
MOHAMMADI: dict[tuple[str, str], dict[str, float]] = {
    ("gutenberg",  "partialReverse"): {"bleu": np.nan, "em": np.nan, "dep_f1": np.nan, "bert_f1": np.nan},
    ("gutenberg",  "localShuffle"):   {"bleu": np.nan, "em": np.nan, "dep_f1": np.nan, "bert_f1": np.nan},
    ("gutenberg",  "wordHop"):        {"bleu": np.nan, "em": np.nan, "dep_f1": np.nan, "bert_f1": np.nan},
    ("bnc_spoken", "partialReverse"): {"bleu": np.nan, "em": np.nan, "dep_f1": np.nan, "bert_f1": np.nan},
    ("bnc_spoken", "localShuffle"):   {"bleu": np.nan, "em": np.nan, "dep_f1": np.nan, "bert_f1": np.nan},
    ("bnc_spoken", "wordHop"):        {"bleu": np.nan, "em": np.nan, "dep_f1": np.nan, "bert_f1": np.nan},
}

# Use a single layer so each sentence appears exactly once
df_focal = df[df["layer"] == focal_layer].copy()

rows = []
for ds in DATASETS:
    for pt in PERTURBATIONS:
        sub = df_focal[(df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)]
        m   = MOHAMMADI.get((ds, pt), {})
        ds_label = DATASET_LABELS.get(ds, ds)
        pt_label = PERT_LABELS.get(pt, pt)

        # Original (quality metrics are 1.0 by definition; PPL is measured)
        rows.append({
            "Dataset":      ds_label,
            "Perturbation": pt_label,
            "Text":         "Original",
            "BLEU":         1.000,
            "EM":           1.000,
            "Dep-F1":       1.000,
            "BERT-F1":      1.000,
            "PPL":          round(sub["ppl_orig"].mean(), 1),
        })
        # Impossible
        rows.append({
            "Dataset":      ds_label,
            "Perturbation": pt_label,
            "Text":         "Impossible",
            "BLEU":         round(sub["bleu_imp"].mean(), 3),
            "EM":           round(sub["em_imp"].mean(), 3),
            "Dep-F1":       round(sub["dep_f1_imp"].mean(), 3),
            "BERT-F1":      round(sub["bert_f1_imp"].mean(), 3),
            "PPL":          round(sub["ppl_imp_stripped"].mean(), 1),
        })
        # Recovered (ours)
        rows.append({
            "Dataset":      ds_label,
            "Perturbation": pt_label,
            "Text":         "Recovered (ours)",
            "BLEU":         round(sub["bleu_rec"].mean(), 3),
            "EM":           round(sub["em_rec"].mean(), 3),
            "Dep-F1":       round(sub["dep_f1_rec"].mean(), 3),
            "BERT-F1":      round(sub["bert_f1_rec"].mean(), 3),
            "PPL":          round(sub["ppl_rec"].mean(), 1),
        })
        # Paper values (recovered only; PPL not reported in paper)
        rows.append({
            "Dataset":      ds_label,
            "Perturbation": pt_label,
            "Text":         "Recovered (paper)",
            "BLEU":         m.get("bleu",    np.nan),
            "EM":           m.get("em",      np.nan),
            "Dep-F1":       m.get("dep_f1",  np.nan),
            "BERT-F1":      m.get("bert_f1", np.nan),
            "PPL":          np.nan,
        })

repl_df = pd.DataFrame(rows)
print(repl_df.to_string(index=False))
repl_df.to_csv(FIGURES_DIR / "replication_table.csv", index=False)
print(f"\n  Saved: replication_table.csv\n")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT A — recovery rate and contamination rate across layers
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting A: recovery / contamination across layers …")

layer_agg = (
    df.groupby(["layer", "dataset", "perturbation"])[["recovery_rate", "contamination_rate"]]
    .mean()
    .reset_index()
)

n_rows, n_cols = len(DATASETS), len(PERTURBATIONS)
fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(4.5 * n_cols, 3.5 * n_rows),
                         sharey=True, sharex=True)
fig.suptitle("Recovery and contamination rate across layers", fontsize=13)

for r, ds in enumerate(DATASETS):
    for c, pt in enumerate(PERTURBATIONS):
        ax  = axes[r, c]
        sub = layer_agg[(layer_agg["dataset"] == ds) & (layer_agg["perturbation"] == pt)]
        ax.plot(sub["layer"], sub["recovery_rate"],      marker="o", linewidth=1.8,
                label="Recovery rate",      color="#4C72B0")
        ax.plot(sub["layer"], sub["contamination_rate"], marker="s", linewidth=1.8,
                label="Contamination rate", color="#DD8452", linestyle="--")
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} / {PERT_LABELS.get(pt, pt)}", fontsize=10)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Rate" if c == 0 else "")
        ax.set_xticks(available_layers)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=0.8)
        if r == 0 and c == 0:
            ax.legend(fontsize=8)

plt.tight_layout()
savefig("recovery_contamination_by_layer")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT B — Jaccard similarity across layers
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting B: Jaccard across layers …")

jaccard_agg = (
    df.groupby(["layer", "dataset", "perturbation"])[["J_orig_imp", "J_orig_rec"]]
    .mean()
    .reset_index()
)

fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(4.5 * n_cols, 3.5 * n_rows),
                         sharey=True, sharex=True)
fig.suptitle("Jaccard similarity across layers", fontsize=13)

for r, ds in enumerate(DATASETS):
    for c, pt in enumerate(PERTURBATIONS):
        ax  = axes[r, c]
        sub = jaccard_agg[(jaccard_agg["dataset"] == ds) & (jaccard_agg["perturbation"] == pt)]
        ax.plot(sub["layer"], sub["J_orig_imp"], marker="o", linewidth=1.8,
                label="J(O, I) — damage",   color="#DD8452")
        ax.plot(sub["layer"], sub["J_orig_rec"], marker="s", linewidth=1.8,
                label="J(O, R) — recovery", color="#4C72B0")
        ax.fill_between(sub["layer"], sub["J_orig_imp"], sub["J_orig_rec"],
                        alpha=0.12, color="#4C72B0")
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} / {PERT_LABELS.get(pt, pt)}", fontsize=10)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Jaccard" if c == 0 else "")
        ax.set_xticks(available_layers)
        ax.set_ylim(0, 1)
        if r == 0 and c == 0:
            ax.legend(fontsize=8)

plt.tight_layout()
savefig("jaccard_by_layer")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT F — Spearman correlation heatmap (SAE vs surface metrics)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting F: correlation heatmap …")

SAE_METRICS  = ["recovery_rate", "mag_recovery_rate", "J_orig_rec", "w_delta_J", "contamination_rate"]
SURF_METRICS = ["bleu_rec", "dep_f1_rec", "bert_f1_rec"]
SAE_LABELS   = {
    "recovery_rate":      "Recovery rate",
    "mag_recovery_rate":  "Mag. recovery rate",
    "J_orig_rec":         "J(O, R)",
    "w_delta_J":          "Weighted ΔJ",
    "contamination_rate": "Contamination rate",
}
SURF_LABELS  = {
    "bleu_rec":    "BLEU",
    "dep_f1_rec":  "Dep-F1",
    "bert_f1_rec": "BERTScore-F1",
}

fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.5), sharey=True)
fig.suptitle(f"Spearman ρ — SAE vs surface metrics  (layer {focal_layer})", fontsize=13)

for col, pt in enumerate(PERTURBATIONS):
    ax  = axes[col]
    sub = df_focal[df_focal["perturbation"] == pt]
    mat = np.full((len(SAE_METRICS), len(SURF_METRICS)), np.nan)
    for i, sm in enumerate(SAE_METRICS):
        for j, sf in enumerate(SURF_METRICS):
            valid = sub[[sm, sf]].dropna()
            if len(valid) >= 3:
                mat[i, j], _ = spearmanr(valid[sm], valid[sf])
    heat = pd.DataFrame(mat,
                        index=[SAE_LABELS[s] for s in SAE_METRICS],
                        columns=[SURF_LABELS[s] for s in SURF_METRICS])
    sns.heatmap(heat, ax=ax, annot=True, fmt=".2f", center=0,
                vmin=-1, vmax=1, cmap="RdBu_r",
                cbar=(col == n_cols - 1))
    ax.set_title(PERT_LABELS.get(pt, pt), fontsize=11)
    ax.set_xlabel("")
    if col > 0:
        ax.set_ylabel("")

plt.tight_layout()
savefig("correlation_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT H — recovery rate distributions per perturbation (violin)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting H: recovery rate distributions …")

pert_order  = [PERT_LABELS[p] for p in PERTURBATIONS]
pert_colors = {PERT_LABELS[p]: PERT_PALETTE[p] for p in PERTURBATIONS}

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 5), sharey=True)
fig.suptitle(f"Recovery rate distribution by perturbation  (layer {focal_layer})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax  = axes[col]
    sub = df_focal[df_focal["dataset"] == ds][["perturbation", "recovery_rate"]].dropna().copy()
    sub["perturbation"] = sub["perturbation"].map(PERT_LABELS)
    sns.violinplot(data=sub, x="perturbation", y="recovery_rate",
                   order=pert_order, palette=pert_colors,
                   inner="box", ax=ax)
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("Recovery rate" if col == 0 else "")
    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=0.8)
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
savefig("recovery_distributions")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT G — exploratory: recovery_rate vs surface metrics
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting G: scatter — recovery rate vs surface metrics …")

SCATTER_PAIRS = [
    ("bleu_rec",   "BLEU"),
    ("dep_f1_rec", "Dep-F1"),
]

fig, axes = plt.subplots(len(DATASETS), len(SCATTER_PAIRS),
                         figsize=(5 * len(SCATTER_PAIRS), 4 * len(DATASETS)))
fig.suptitle(f"Recovery rate vs surface metrics  (layer {focal_layer})", fontsize=13)

for r, ds in enumerate(DATASETS):
    for c, (surf_col, surf_label) in enumerate(SCATTER_PAIRS):
        ax = axes[r, c]
        for pt in PERTURBATIONS:
            sub = df_focal[
                (df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)
            ][[surf_col, "recovery_rate"]].dropna()
            ax.scatter(sub[surf_col], sub["recovery_rate"],
                       label=PERT_LABELS.get(pt, pt),
                       color=PERT_PALETTE[pt], alpha=0.4, s=18, linewidths=0)
        ax.set_xlabel(surf_label)
        ax.set_ylabel("Recovery rate" if c == 0 else "")
        ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=10)
        ax.set_ylim(0, 1)
        if r == 0 and c == 0:
            ax.legend(fontsize=8, markerscale=2)

plt.tight_layout()
savefig("scatter_recovery_vs_surface")

# ══════════════════════════════════════════════════════════════════════════════
# EMPIRICAL CHECK 1 — active feature counts across layers
# Shows how perturbation changes the size of the active feature set.
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting: active feature counts across layers …")

active_agg = (
    df.groupby(["layer", "dataset", "perturbation"])[["n_active_orig", "n_active_imp", "n_active_rec"]]
    .mean()
    .reset_index()
)

fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(4.5 * n_cols, 3.5 * n_rows),
                         sharey=True, sharex=True)
fig.suptitle("Mean active feature count across layers", fontsize=13)

for r, ds in enumerate(DATASETS):
    for c, pt in enumerate(PERTURBATIONS):
        ax  = axes[r, c]
        sub = active_agg[(active_agg["dataset"] == ds) & (active_agg["perturbation"] == pt)]
        ax.plot(sub["layer"], sub["n_active_orig"], marker="o", linewidth=1.8,
                label="Original",   color="#4C72B0")
        ax.plot(sub["layer"], sub["n_active_imp"],  marker="s", linewidth=1.8,
                label="Impossible", color="#DD8452", linestyle="--")
        ax.plot(sub["layer"], sub["n_active_rec"],  marker="^", linewidth=1.8,
                label="Recovered",  color="#55A868", linestyle=":")
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} / {PERT_LABELS.get(pt, pt)}", fontsize=10)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Mean active features" if c == 0 else "")
        ax.set_xticks(available_layers)
        if r == 0 and c == 0:
            ax.legend(fontsize=8)

plt.tight_layout()
savefig("active_feature_counts_by_layer")


# ══════════════════════════════════════════════════════════════════════════════
# EMPIRICAL CHECK 2 — sentence length vs recovery rate
# Reveals whether long sentences are harder to recover (known issue with
# Gutenberg sentences causing repetitive output in the recovery model).
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting: sentence length vs recovery rate …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.5 * len(DATASETS), 4.5), sharey=True)
fig.suptitle(f"Sentence length vs recovery rate  (layer {focal_layer})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax = axes[col]
    for pt in PERTURBATIONS:
        sub = df_focal[
            (df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)
        ][["orig_wlen", "recovery_rate"]].dropna()
        ax.scatter(sub["orig_wlen"], sub["recovery_rate"],
                   label=PERT_LABELS.get(pt, pt),
                   color=PERT_PALETTE[pt], alpha=0.35, s=18, linewidths=0)
    ax.set_xlabel("Sentence length (words)")
    ax.set_ylabel("Recovery rate" if col == 0 else "")
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_ylim(0, 1)
    if col == 0:
        ax.legend(fontsize=8, markerscale=2)

plt.tight_layout()
savefig("sentence_length_vs_recovery")


# ══════════════════════════════════════════════════════════════════════════════
# EMPIRICAL CHECK 3 — n_lost distribution per perturbation
# How many features are actually lost? Distributions with many zeros mean
# recovery_rate means little for those sentences.
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting: n_lost distributions …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 5), sharey=True)
fig.suptitle(f"Lost feature count distribution by perturbation  (layer {focal_layer})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax  = axes[col]
    sub = df_focal[df_focal["dataset"] == ds][["perturbation", "n_lost"]].dropna().copy()
    sub["perturbation"] = sub["perturbation"].map(PERT_LABELS)
    sns.violinplot(data=sub, x="perturbation", y="n_lost",
                   order=pert_order, palette=pert_colors,
                   inner="box", ax=ax)
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("n_lost" if col == 0 else "")
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
savefig("lost_feature_distributions")


# ══════════════════════════════════════════════════════════════════════════════
# EMPIRICAL CHECK 4 — weighted vs binary recovery rate scatter
# If they diverge, a few large activations are dominating the weighted metric.
# Should lie roughly on the diagonal; systematic deviations are informative.
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting: weighted vs binary recovery rate …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 4.5), sharey=True)
fig.suptitle(f"Binary vs magnitude-weighted recovery rate  (layer {focal_layer})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax = axes[col]
    for pt in PERTURBATIONS:
        sub = df_focal[
            (df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)
        ][["recovery_rate", "mag_recovery_rate"]].dropna()
        ax.scatter(sub["recovery_rate"], sub["mag_recovery_rate"],
                   label=PERT_LABELS.get(pt, pt),
                   color=PERT_PALETTE[pt], alpha=0.35, s=18, linewidths=0)
    # diagonal reference line
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Binary recovery rate")
    ax.set_ylabel("Mag. recovery rate" if col == 0 else "")
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if col == 0:
        ax.legend(fontsize=8, markerscale=2)

plt.tight_layout()
savefig("weighted_vs_binary_recovery")


# ══════════════════════════════════════════════════════════════════════════════
# EMPIRICAL CHECK 5 — ΔJ distribution per perturbation
# Positive = recovery pulled the representation back toward original.
# How consistent is this, and does it vary by perturbation type?
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting: delta-J distributions …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 5), sharey=True)
fig.suptitle(f"ΔJ distribution by perturbation  (layer {focal_layer})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax  = axes[col]
    sub = df_focal[df_focal["dataset"] == ds][["perturbation", "delta_J"]].dropna().copy()
    sub["perturbation"] = sub["perturbation"].map(PERT_LABELS)
    sns.violinplot(data=sub, x="perturbation", y="delta_J",
                   order=pert_order, palette=pert_colors,
                   inner="box", ax=ax)
    ax.axhline(0, color="red", linestyle="--", linewidth=0.9)
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("ΔJ  [J(O,R) − J(O,I)]" if col == 0 else "")
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
savefig("delta_j_distributions")

print(f"\nDone. All figures saved to {FIGURES_DIR}")
