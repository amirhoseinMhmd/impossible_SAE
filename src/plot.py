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
parser.add_argument("--show", action="store_true",
                    help="Display figures interactively in addition to saving them.")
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
PERTURBATIONS = ["localShuffle", "partialReverse", "wordHop"]   # LS → PR → WH (supervisor order)
# keep only perturbations that are actually in the data
PERTURBATIONS = [p for p in PERTURBATIONS if p in df["perturbation"].unique()]

print(f"Dataset      : {DATASET_PATH}  ({len(df)} rows)")
print(f"Layers       : {available_layers}")
print(f"Focal layer  : {focal_layer}")
print(f"Figures dir  : {FIGURES_DIR}\n")

# ── display helpers ───────────────────────────────────────────────────────────

PERT_PALETTE = {
    "partialReverse": "#1f77b4",
    "localShuffle":   "#ff7f0e",
    "wordHop":        "#2ca02c",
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


def label_panel(ax, letter: str, title: str = "", offset: float = -0.22):
    """Add an '(a) Title' label below the x-axis, centred under the panel."""
    txt = f"({letter})" + (f"  {title}" if title else "")
    ax.text(0.5, offset, txt, transform=ax.transAxes,
            fontsize=10, ha="center", va="top")


def savefig(name: str):
    path = FIGURES_DIR / f"{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path.name}")
    if args.show:
        plt.show()
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 1 — Replication table
# Columns: condition × {BLEU, EM, Dep-F1, ADL, PPL} + Mohammadi {BLEU, EM}
# Rows: Original (ADL/PPL reference) | Impossible | Recovered (ours) | Mohammadi
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("EXPERIMENT 1: REPLICATION TABLE")
print("=" * 60)

# Fill in from Table 1 of Mohammadi et al. (2025).
# Keys: (dataset, perturbation). Values: recovered-condition BLEU and EM.
MOHAMMADI: dict[tuple[str, str], dict[str, float]] = {
    ("bnc_spoken", "localShuffle"):   {"bleu": 0.42, "em": 0.18, "dep_f1": 0.55},
    ("bnc_spoken", "partialReverse"): {"bleu": 0.55, "em": 0.29, "dep_f1": 0.66},
    ("bnc_spoken", "wordHop"):        {"bleu": 0.60, "em": 0.33, "dep_f1": np.nan},
    ("gutenberg",  "localShuffle"):   {"bleu": 0.69, "em": 0.25, "dep_f1": 0.75},
    ("gutenberg",  "partialReverse"): {"bleu": 0.82, "em": 0.52, "dep_f1": 0.87},
    ("gutenberg",  "wordHop"):        {"bleu": 0.78, "em": 0.39, "dep_f1": np.nan},
}

# Use a single focal layer so each sentence appears exactly once
df_focal = df[df["layer"] == focal_layer].copy()

rows = []
for ds in DATASETS:
    for pt in PERTURBATIONS:
        sub = df_focal[(df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)]
        m   = MOHAMMADI.get((ds, pt), {})
        rows.append({
            "Dataset":      DATASET_LABELS.get(ds, ds),
            "Perturbation": PERT_LABELS.get(pt, pt),
            "BLEU":         round(sub["bleu_rec"].mean(),    2),
            "EM":           round(sub["em_rec"].mean(),      2),
            "Dep-F1":       round(sub["dep_f1_rec"].mean(),  2),
            "Moh. BLEU":    m.get("bleu",   np.nan),
            "Moh. EM":      m.get("em",     np.nan),
            "Moh. Dep-F1":  m.get("dep_f1", np.nan),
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
                label="Recovery rate",      color="#1f77b4")
        ax.plot(sub["layer"], sub["contamination_rate"], marker="s", linewidth=1.8,
                label="Contamination rate", color="#ff7f0e", linestyle="--")
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} / {PERT_LABELS.get(pt, pt)}", fontsize=10)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Rate" if c == 0 else "")
        ax.set_xticks(available_layers)
        ax.set_ylim(0, 1)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=0.8)
        if r == 0 and c == 0:
            ax.legend(fontsize=8, handlelength=3)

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
                label="J(O, I) - damage",   color="#ff7f0e")
        ax.plot(sub["layer"], sub["J_orig_rec"], marker="s", linewidth=1.8,
                label="J(O, R) - recovery", color="#1f77b4")
        ax.fill_between(sub["layer"], sub["J_orig_imp"], sub["J_orig_rec"],
                        alpha=0.12, color="#1f77b4")
        ax.set_title(f"{DATASET_LABELS.get(ds, ds)} / {PERT_LABELS.get(pt, pt)}", fontsize=10)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Jaccard" if c == 0 else "")
        ax.set_xticks(available_layers)
        ax.set_ylim(0, 1)
        if r == 0 and c == 0:
            ax.legend(fontsize=8, handlelength=3)

plt.tight_layout()
savefig("jaccard_by_layer")


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 3 — Layer-wise dynamics: recovery rate, J(O,I), J(O,R) (1×3)
# Plot A: Mean recovery rate by layer — one line per (perturbation × dataset)
# Plot B: Mean J(O,I) by layer — perturbed feature similarity to original
# Plot C: Mean J(O,R) by layer — recovered feature similarity to original
# Color  = perturbation (consistent palette)
# Style  = dataset (solid = BNC, dashed = Gutenberg)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Exp 3: layer-wise dynamics …")

layer_agg_full = (
    df.groupby(["layer", "dataset", "perturbation"])[
        ["recovery_rate", "delta_J", "J_orig_imp", "J_orig_rec"]
    ]
    .mean()
    .reset_index()
)

DS_LINESTYLES = {ds: ls for ds, ls in zip(DATASETS, ["-", "--"])}

fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("")

for pt in PERTURBATIONS:
    color = PERT_PALETTE[pt]
    for ds in DATASETS:
        sub = layer_agg_full[
            (layer_agg_full["dataset"] == ds) &
            (layer_agg_full["perturbation"] == pt)
        ].sort_values("layer")
        lbl = f"{PERT_LABELS[pt]} - {DATASET_LABELS.get(ds, ds)}"
        ls  = DS_LINESTYLES[ds]

        ax_a.plot(sub["layer"], sub["recovery_rate"],
                  color=color, linestyle=ls, marker="o", markersize=3.5,
                  linewidth=1.8, label=lbl)
        ax_b.plot(sub["layer"], sub["J_orig_imp"],
                  color=color, linestyle=ls, marker="o", markersize=3.5,
                  linewidth=1.8, label=lbl)
        ax_c.plot(sub["layer"], sub["J_orig_rec"],
                  color=color, linestyle=ls, marker="o", markersize=3.5,
                  linewidth=1.8, label=lbl)

ax_a.set_xlabel("Layer")
ax_a.set_ylabel("Mean Recovery Rate")
ax_a.set_title("")
ax_a.set_xticks(available_layers)
ax_a.set_ylim(0, 1)
ax_a.legend(fontsize=7, ncol=2, loc="lower right", handlelength=3)
label_panel(ax_a, "a", title="Recovery Rate by Layer", offset=-0.18)

ax_b.set_xlabel("Layer")
ax_b.set_ylabel("Mean J(O, I)")
ax_b.set_title("")
ax_b.set_xticks(available_layers)
ax_b.set_ylim(0, 1)
ax_b.legend(fontsize=7, ncol=2, loc="upper right", handlelength=3)
label_panel(ax_b, "b", title="Perturbed Feature Similarity by Layer", offset=-0.18)

ax_c.set_xlabel("Layer")
ax_c.set_ylabel("Mean J(O, R)")
ax_c.set_title("")
ax_c.set_xticks(available_layers)
ax_c.set_ylim(0, 1)
ax_c.legend(fontsize=7, ncol=2, loc="upper right", handlelength=3)
label_panel(ax_c, "c", title="Recovered Feature Similarity by Layer", offset=-0.18)

plt.tight_layout()
savefig("exp3_layer_dynamics")


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 4 — Spearman correlation heatmap (SAE vs surface metrics)
# SAE rows:    Recovery Rate | Contamination Rate | ΔJ
# Surface cols: BLEU | EM | Dep-F1 | BERTScore-F1
# One panel per perturbation; * = p < 0.05, ** = p < 0.01
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Exp 4: correlation heatmap …")

SAE_METRICS  = ["recovery_rate", "contamination_rate", "delta_J"]
SURF_METRICS = ["bleu_rec", "em_rec", "dep_f1_rec", "bert_f1_rec"]
SAE_LABELS   = {
    "recovery_rate":      "Recovery Rate",
    "contamination_rate": "Contamination Rate",
    "delta_J":            "ΔJ",
}
SURF_LABELS  = {
    "bleu_rec":    "BLEU",
    "em_rec":      "EM",
    "dep_f1_rec":  "Dep-F1",
    "bert_f1_rec": "BERTScore",
}

fig, axes = plt.subplots(1, n_cols, figsize=(4.0 * n_cols, 3.5), sharey=True)
fig.suptitle("")

for col, pt in enumerate(PERTURBATIONS):
    ax  = axes[col]
    sub = df_focal[df_focal["perturbation"] == pt]
    mat  = np.full((len(SAE_METRICS), len(SURF_METRICS)), np.nan)
    pmat = np.full_like(mat, np.nan)
    for i, sm in enumerate(SAE_METRICS):
        for j, sf in enumerate(SURF_METRICS):
            valid = sub[[sm, sf]].dropna()
            if len(valid) >= 3:
                mat[i, j], pmat[i, j] = spearmanr(valid[sm], valid[sf])

    heat = pd.DataFrame(mat,
                        index=[SAE_LABELS[s] for s in SAE_METRICS],
                        columns=[SURF_LABELS[s] for s in SURF_METRICS])

    # Significance stars as annotation overlay
    annot = np.full(mat.shape, "", dtype=object)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                stars = "**" if pmat[i, j] < 0.01 else ("*" if pmat[i, j] < 0.05 else "")
                annot[i, j] = f"{mat[i, j]:.2f}{stars}"

    sns.heatmap(heat, ax=ax, annot=annot, fmt="", center=0,
                vmin=-1, vmax=1, cmap="RdBu_r",
                cbar=(col == n_cols - 1))
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    if col > 0:
        ax.set_ylabel("")
    label_panel(ax, "abc"[col], title=PERT_LABELS.get(pt, pt), offset=-0.18)

plt.tight_layout()
savefig("correlation_heatmap")


# ══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT 2 — Recovery & contamination rate distributions (2×2 violin grid)
# Rows: Recovery Rate (top) | Contamination Rate (bottom)
# Cols: BNC Spoken | Gutenberg
# X-axis: perturbation (LS → PR → WH)
# ══════════════════════════════════════════════════════════════════════════════
print("Plotting Exp 2: recovery & contamination distributions …")

pert_order  = [PERT_LABELS[p] for p in PERTURBATIONS]
pert_colors = {PERT_LABELS[p]: PERT_PALETTE[p] for p in PERTURBATIONS}

VIOLIN_METRICS = [
    ("recovery_rate",      "Recovery Rate",      1.0),
    ("contamination_rate", "Contamination Rate", 0.0),
]

n_panels = len(VIOLIN_METRICS) * len(DATASETS)
fig, axes = plt.subplots(1, n_panels, figsize=(3.5 * n_panels, 4), sharey=False)
fig.suptitle("")

panels = [(metric_col, metric_label, ref_line, ds)
          for (metric_col, metric_label, ref_line) in VIOLIN_METRICS
          for ds in DATASETS]

for col, (metric_col, metric_label, ref_line, ds) in enumerate(panels):
    ax  = axes[col]
    sub = df_focal[df_focal["dataset"] == ds][["perturbation", metric_col]].dropna().copy()
    sub["perturbation"] = sub["perturbation"].map(PERT_LABELS)
    sns.violinplot(data=sub, x="perturbation", y=metric_col,
                   order=pert_order, palette=pert_colors,
                   inner="box", ax=ax)
    ax.axhline(ref_line, color="grey", linestyle="--", linewidth=0.9)
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel(metric_label if col == 0 or col == 2 else "")
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(axis="x", labelrotation=15)
    short_title = f"{metric_label} - {DATASET_LABELS.get(ds, ds)}"
    label_panel(ax, "abcd"[col], title=short_title, offset=-0.38)

plt.tight_layout()
savefig("exp2_violin")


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
                label="Original",   color="#1f77b4")
        ax.plot(sub["layer"], sub["n_active_imp"],  marker="s", linewidth=1.8,
                label="Impossible", color="#ff7f0e", linestyle="--")
        ax.plot(sub["layer"], sub["n_active_rec"],  marker="^", linewidth=1.8,
                label="Recovered",  color="#2ca02c", linestyle=":")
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
