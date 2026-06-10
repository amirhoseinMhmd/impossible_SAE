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

# CLI

parser = argparse.ArgumentParser()
parser.add_argument("--layer",      type=int, default=None,
                    help="Focal layer for per-layer figures (heatmap, violin, scatter). "
                         "Defaults to the median available layer.")
parser.add_argument("--avg-layers", action="store_true",
                    help="Average SAE metrics across all layers instead of using a single "
                         "focal layer. Overrides --layer for per-layer figures.")
parser.add_argument("--show", action="store_true",
                    help="Display figures interactively in addition to saving them.")
args = parser.parse_args()

DATASET_PATH = Path(RESULTS_DIR) / "dataset.csv"

if not DATASET_PATH.exists():
    print(f"Error: dataset not found at {DATASET_PATH}")
    print("Run build_dataset.py first.")
    sys.exit(1)

df = pd.read_csv(DATASET_PATH)
available_layers = sorted(df["layer"].unique().tolist())
focal_layer = args.layer if args.layer is not None else available_layers[len(available_layers) // 2]
USE_AVG = args.avg_layers

# Figures subdirectory: L{n} or avg
layer_label = "avg" if USE_AVG else f"L{focal_layer}"
FIGURES_DIR = Path(RESULTS_DIR) / "figures" / layer_label
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Focal dataframe: single layer or mean across all layers
_META_COLS = ["sentence_idx", "dataset", "perturbation",
              "original", "impossible", "recovered", "orig_wlen", "is_passthrough"]
_NUM_COLS  = [c for c in df.columns
              if c not in _META_COLS + ["layer"]
              and pd.api.types.is_numeric_dtype(df[c])]

if USE_AVG:
    df_focal = (
        df.groupby(["sentence_idx", "dataset", "perturbation"])[_NUM_COLS]
        .mean()
        .reset_index()
    )
    _meta = (df[_META_COLS]
             .drop_duplicates(subset=["sentence_idx", "dataset", "perturbation"]))
    df_focal = df_focal.merge(_meta, on=["sentence_idx", "dataset", "perturbation"])
else:
    df_focal = df[df["layer"] == focal_layer].copy()

DATASETS      = sorted(df["dataset"].unique().tolist())
# Ordered by severity of locality violation: WH (least) → PR → LS → FS (most)
PERTURBATIONS = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]
# keep only perturbations that are actually in the data
PERTURBATIONS = [p for p in PERTURBATIONS if p in df["perturbation"].unique()]

print(f"Dataset      : {DATASET_PATH}  ({len(df)} rows)")
print(f"Layers       : {available_layers}")
print(f"Focal layer  : {'avg (all layers)' if USE_AVG else focal_layer}")
print(f"Figures dir  : {FIGURES_DIR}\n")

# display helpers

PERT_PALETTE = {
    "wordHop":        "#2ca02c",   
    "partialReverse": "#1f77b4",   
    "localShuffle":   "#ff7f0e",   
    "fullShuffle":    "#d62728",   
}
DATASET_PALETTE = {
    "bnc_spoken": "#1f77b4",   
    "gutenberg":  "#ff7f0e",   
}
DATASET_LABELS = {
    "gutenberg":  "Gutenberg",
    "bnc_spoken": "BNC Spoken",
}
PERT_LABELS = {
    "wordHop":        "Word Hop",
    "partialReverse": "Partial Reverse",
    "localShuffle":   "Local Shuffle",
    "fullShuffle":    "Full Shuffle",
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


# EXPERIMENT 1 — Replication table
print("=" * 60)
print("EXPERIMENT 1: REPLICATION TABLE")
print("=" * 60)

# Values are found in Table 1 of Mohammadi et al. (2026).
# WordHop does not change syntactic structure, so ADL and Dep-F1 are not reported.
MOHAMMADI: dict[tuple[str, str], dict[str, float]] = {
    ("bnc_spoken", "localShuffle"):   {"bleu": 0.42, "em": 0.18, "adl": 2.37, "dep_f1": 0.55},
    ("bnc_spoken", "partialReverse"): {"bleu": 0.55, "em": 0.29, "adl": 2.48, "dep_f1": 0.67},
    ("bnc_spoken", "wordHop"):        {"bleu": 0.60, "em": 0.33, "adl": np.nan, "dep_f1": np.nan},
    ("gutenberg",  "localShuffle"):   {"bleu": 0.69, "em": 0.25, "adl": 3.26, "dep_f1": 0.77},
    ("gutenberg",  "partialReverse"): {"bleu": 0.82, "em": 0.52, "adl": 3.31, "dep_f1": 0.86},
    ("gutenberg",  "wordHop"):        {"bleu": 0.78, "em": 0.39, "adl": np.nan, "dep_f1": np.nan},
}

rows = []
for ds in DATASETS:
    for pt in PERTURBATIONS:
        sub = df_focal[(df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)]
        m   = MOHAMMADI.get((ds, pt), {})
        wh  = (pt == "wordHop")
        rows.append({
            "Dataset":      DATASET_LABELS.get(ds, ds),
            "Perturbation": PERT_LABELS.get(pt, pt),
            "BLEU":         round(sub["bleu_rec"].mean(),   2),
            "EM":           round(sub["em_rec"].mean(),     2),
            "ADL":          np.nan if wh else round(sub["adl_rec"].mean(),    2),
            "Dep-F1":       np.nan if wh else round(sub["dep_f1_rec"].mean(), 2),
            "Moh. BLEU":    m.get("bleu",    np.nan),
            "Moh. EM":      m.get("em",      np.nan),
            "Moh. ADL":     m.get("adl",     np.nan),
            "Moh. Dep-F1":  m.get("dep_f1",  np.nan),
        })

repl_df = pd.DataFrame(rows)
print(repl_df.to_string(index=False))
repl_df.to_csv(FIGURES_DIR / "replication_table.csv", index=False)
print(f"\n  Saved: replication_table.csv\n")


# PLOT recovery rate and contamination rate across layers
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


# PLOT Jaccard similarity across layers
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


# EXPERIMENT 3 Layer-wise dynamics
print("Plotting Exp 3: layer-wise dynamics (1×2 grid) …")

layer_agg_full = (
    df.groupby(["layer", "dataset", "perturbation"])[
        ["J_orig_imp", "J_orig_rec"]
    ]
    .mean()
    .reset_index()
)

DS_LINESTYLES = {"bnc_spoken": "-", "gutenberg": "--"}

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5), sharey=True, sharex=True)
fig.suptitle("")

for pt in PERTURBATIONS:
    for ds in DATASETS:
        sub = layer_agg_full[
            (layer_agg_full["dataset"] == ds) &
            (layer_agg_full["perturbation"] == pt)
        ].sort_values("layer")
        lbl = f"{PERT_LABELS[pt]} — {DATASET_LABELS[ds]}"
        ls  = DS_LINESTYLES[ds]
        ax_a.plot(sub["layer"], sub["J_orig_imp"],
                  color=PERT_PALETTE[pt], linestyle=ls, marker="o",
                  markersize=3.5, linewidth=1.8, label=lbl)
        ax_b.plot(sub["layer"], sub["J_orig_rec"],
                  color=PERT_PALETTE[pt], linestyle=ls, marker="o",
                  markersize=3.5, linewidth=1.8, label=lbl)

for ax, ylabel, letter in [
    (ax_a, "Mean J(O, I)", "a"),
    (ax_b, "Mean J(O, R)", "b"),
]:
    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks(available_layers)
    ax.tick_params(labelsize=11)
    ax.set_ylim(0, 1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    label_panel(ax, letter, offset=-0.16)

handles, labels = ax_a.get_legend_handles_labels()
fig.legend(handles, labels,
           loc="lower center", ncol=4, fontsize=9,
           handlelength=3, frameon=False,
           bbox_to_anchor=(0.5, -0.01))

plt.tight_layout(rect=[0, 0.10, 1, 1])
savefig("exp3_layer_dynamics")


# (unused) EXPERIMENT Spearman correlation heatmap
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
    label_panel(ax, "abcd"[col], title=PERT_LABELS.get(pt, pt), offset=-0.18)

plt.tight_layout()
savefig("correlation_heatmap")


# EXPERIMENT 2 Recovery & contamination rate distributions
print("Plotting Exp 2: recovery & contamination distributions …")

pert_order_labels = [PERT_LABELS[p] for p in PERTURBATIONS]

VIOLIN_METRICS = [
    ("recovery_rate",      "Recovery Rate",      1.0, "a"),
    ("contamination_rate", "Contamination Rate", 0.0, "b"),
]

# Build long-format dataframe with labelled columns
df_viol = df_focal[["dataset", "perturbation", "recovery_rate", "contamination_rate"]].copy()
df_viol["Perturbation"] = df_viol["perturbation"].map(PERT_LABELS)
df_viol["Dataset"]      = df_viol["dataset"].map(DATASET_LABELS)
dataset_order = [DATASET_LABELS[ds] for ds in DATASETS]

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
fig.suptitle("")

for ax, (metric_col, metric_label, ref_line, letter) in zip(axes, VIOLIN_METRICS):
    sub = df_viol[["Perturbation", "Dataset", metric_col]].dropna()
    sns.violinplot(
        data=sub,
        x="Perturbation", y=metric_col, hue="Dataset",
        order=pert_order_labels, hue_order=dataset_order,
        palette={"BNC Spoken": DATASET_PALETTE["bnc_spoken"],
                 "Gutenberg":  DATASET_PALETTE["gutenberg"]},
        inner="box", cut=0, width=0.85, linewidth=0.8,
        inner_kws={"box_width": 4, "whis_width": 1.2, "color": "#2a2a2a"},
        ax=ax,
    )
    ax.axhline(ref_line, color="grey", linestyle="--", linewidth=0.9)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel(metric_label, fontsize=11)
    ax.tick_params(axis="x", labelrotation=10, labelsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # legend only on first panel
    if letter == "a":
        ax.legend(title="", fontsize=9, loc="lower left")
    else:
        ax.get_legend().remove()
    label_panel(ax, letter, title=metric_label, offset=-0.18)

plt.tight_layout()
savefig("exp2_violin")


# PLOT exploratory: recovery_rate vs surface metrics
print("Plotting G: scatter — recovery rate vs surface metrics …")

SCATTER_PAIRS = [
    ("bleu_rec",   "BLEU"),
    ("dep_f1_rec", "Dep-F1"),
]

fig, axes = plt.subplots(len(DATASETS), len(SCATTER_PAIRS),
                         figsize=(5 * len(SCATTER_PAIRS), 4 * len(DATASETS)))
fig.suptitle(f"Recovery rate vs surface metrics  ({layer_label})", fontsize=13)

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

# active feature counts across layers
# Shows how perturbation changes the size of the active feature set.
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


# sentence length vs recovery rate
# Reveals whether long sentences are harder to recover
print("Plotting: sentence length vs recovery rate …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5.5 * len(DATASETS), 4.5), sharey=True)
fig.suptitle(f"Sentence length vs recovery rate  ({layer_label})", fontsize=13)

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


# n_lost distribution per perturbation
print("Plotting: n_lost distributions …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 5), sharey=True)
fig.suptitle(f"Lost feature count distribution by perturbation  ({layer_label})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax  = axes[col]
    sub = df_focal[df_focal["dataset"] == ds][["perturbation", "n_lost"]].dropna().copy()
    sub["perturbation"] = sub["perturbation"].map(PERT_LABELS)
    sns.violinplot(data=sub, x="perturbation", y="n_lost",
                   order=pert_order_labels, palette={PERT_LABELS[p]: PERT_PALETTE[p] for p in PERTURBATIONS},
                   inner="box", inner_kws={"box_width": 4, "whis_width": 1.2, "color": "#2a2a2a"},
                   ax=ax)
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("n_lost" if col == 0 else "")
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
savefig("lost_feature_distributions")


# weighted vs binary: 2x2 grid (rows=metric, cols=dataset)
print("Plotting: weighted vs binary recovery + contamination …")

METRIC_PAIRS = [
    ("recovery_rate",      "mag_recovery_rate",      "Binary recovery rate",      "Mag. recovery rate"),
    ("contamination_rate", "mag_contamination_rate",  "Binary contamination rate", "Mag. contamination rate"),
]

fig, axes = plt.subplots(2, len(DATASETS), figsize=(5 * len(DATASETS), 9), sharey="row")
fig.suptitle(f"Binary vs magnitude-weighted metrics  ({layer_label})", fontsize=13)

for row, (bin_col, mag_col, xlabel, ylabel) in enumerate(METRIC_PAIRS):
    for col, ds in enumerate(DATASETS):
        ax = axes[row, col]
        for pt in PERTURBATIONS:
            sub = df_focal[
                (df_focal["dataset"] == ds) & (df_focal["perturbation"] == pt)
            ][[bin_col, mag_col]].dropna()
            ax.scatter(sub[bin_col], sub[mag_col],
                       label=PERT_LABELS.get(pt, pt),
                       color=PERT_PALETTE[pt], alpha=0.35, s=18, linewidths=0)
        ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel if col == 0 else "", fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if row == 0:
            ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
        if row == 0 and col == 0:
            ax.legend(fontsize=8, markerscale=2)

plt.tight_layout()
savefig("weighted_vs_binary_recovery")


# ΔJ distribution per perturbation
print("Plotting: delta-J distributions …")

fig, axes = plt.subplots(1, len(DATASETS), figsize=(5 * len(DATASETS), 5), sharey=True)
fig.suptitle(f"ΔJ distribution by perturbation  ({layer_label})", fontsize=13)

for col, ds in enumerate(DATASETS):
    ax  = axes[col]
    sub = df_focal[df_focal["dataset"] == ds][["perturbation", "delta_J"]].dropna().copy()
    sub["perturbation"] = sub["perturbation"].map(PERT_LABELS)
    sns.violinplot(data=sub, x="perturbation", y="delta_J",
                   order=pert_order_labels, palette={PERT_LABELS[p]: PERT_PALETTE[p] for p in PERTURBATIONS},
                   inner="box", inner_kws={"box_width": 4, "whis_width": 1.2, "color": "#2a2a2a"},
                   ax=ax)
    ax.axhline(0, color="red", linestyle="--", linewidth=0.9)
    ax.set_title(DATASET_LABELS.get(ds, ds), fontsize=11)
    ax.set_xlabel("")
    ax.set_ylabel("ΔJ  [J(O,R) − J(O,I)]" if col == 0 else "")
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
savefig("delta_j_distributions")

# APPENDIX — WordHop passthrough analysis
print("Plotting appendix: WordHop passthrough analysis …")

if "wordHop" in PERTURBATIONS:
    wh_avg   = df_focal[df_focal["perturbation"] == "wordHop"].copy()
    wh_layer = df[df["perturbation"] == "wordHop"].copy()

    PT_PALETTE = {"All": "#1f77b4", "No passthrough": "#ff7f0e"}
    PT_ORDER   = ["All", "No passthrough"]

    VIOLIN_METRICS_PT = [
        ("recovery_rate",      "Recovery Rate",      1.0),
        ("contamination_rate", "Contamination Rate", 0.0),
    ]

    fig, axes = plt.subplots(
        len(DATASETS), 3,
        figsize=(14, 4.2 * len(DATASETS)),
        gridspec_kw={"width_ratios": [1, 1, 2]},
    )
    fig.suptitle("")

    _letters  = "abcdefgh"
    _panel    = 0

    for r, ds in enumerate(DATASETS):
        ds_label = DATASET_LABELS.get(ds, ds)

        # Violin panels 
        for c, (col, label, ref) in enumerate(VIOLIN_METRICS_PT):
            ax = axes[r, c]

            sub_all  = wh_avg[wh_avg["dataset"] == ds][[col]].copy()
            sub_all["Condition"] = "All"
            sub_nopt = wh_avg[(wh_avg["dataset"] == ds) & (~wh_avg["is_passthrough"])][[col]].copy()
            sub_nopt["Condition"] = "No passthrough"
            sub = pd.concat([sub_all, sub_nopt], ignore_index=True).dropna()

            sns.violinplot(data=sub, x="Condition", y=col, hue="Condition",
                           order=PT_ORDER, palette=PT_PALETTE, legend=False,
                           inner="box", ax=ax)
            ax.axhline(ref, color="grey", linestyle="--", linewidth=0.9)
            ax.set_ylim(-0.05, 1.05)
            ax.set_xlabel("")
            ax.set_ylabel(label if c == 0 else "")
            ax.tick_params(axis="x", labelrotation=10)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            label_panel(ax, _letters[_panel],
                        title=f"{label} — {ds_label}", offset=-0.28)
            _panel += 1

        # J per-layer line plot 
        ax = axes[r, 2]

        for pt_flag, cond_label, ls in [(None, "All", "-"), (False, "No passthrough", "--")]:
            sub = wh_layer[wh_layer["dataset"] == ds]
            if pt_flag is not None:
                sub = sub[sub["is_passthrough"] == pt_flag]
            agg = sub.groupby("layer")[["J_orig_imp", "J_orig_rec"]].mean().reset_index()

            ax.plot(agg["layer"], agg["J_orig_imp"],
                    color="#ff7f0e", linestyle=ls, marker="o", markersize=3.5,
                    linewidth=1.8, label=f"J(O,I) — {cond_label}")
            ax.plot(agg["layer"], agg["J_orig_rec"],
                    color="#1f77b4", linestyle=ls, marker="s", markersize=3.5,
                    linewidth=1.8, label=f"J(O,R) — {cond_label}")

        ax.set_xlabel("Layer")
        ax.set_ylabel("Jaccard similarity")
        ax.set_xticks(available_layers)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7.5, handlelength=3, loc="lower left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        label_panel(ax, _letters[_panel],
                    title=f"J(O,I) and J(O,R) by Layer — {ds_label}", offset=-0.28)
        _panel += 1

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    savefig("appendix_wordhop_passthrough")
else:
    print("  Skipped (wordHop not in data).")


print(f"\nDone. All figures saved to {FIGURES_DIR}")
