"""
plot_qualitative.py — stacked bar chart of qualitative feature categories
for Experiment 5 (pilot). Reads the group CSVs and plots category distribution
per layer group per perturbation.

Usage (from repo root):
    python src/plot_qualitative.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

GROUPS_DIR = Path("results/N999_mean/qualitative/groups")
OUT_PATH   = Path("results/N999_mean/figures/exp5_qualitative.png")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Load all CSVs ─────────────────────────────────────────────────────────────

files = list(GROUPS_DIR.glob("*.csv"))
dfs = []
for f in files:
    parts = f.stem.split("_")          # e.g. gutenberg_partialReverse_early
    dataset     = parts[0]
    perturbation = parts[1]
    group       = parts[2]
    df = pd.read_csv(f)
    df["perturbation"] = perturbation
    df["group"]        = group
    dfs.append(df)

df_all = pd.concat(dfs, ignore_index=True)

# Keep only LOST set, one row per unique feature per condition
df_lost = (
    df_all[df_all["set"] == "LOST"]
    .drop_duplicates(subset=["feature_id", "perturbation", "group"])
    .copy()
)

# ── Category colours (tab10) ──────────────────────────────────────────────────

CATEGORIES = [
    "Punctuation",
    "Positional/Structural",
    "Syntactic",
    "Semantic/Topical",
    "Tokenization, Symbols",
]

COLORS = {
    "Punctuation":           "#1f77b4",
    "Positional/Structural": "#ff7f0e",
    "Syntactic":             "#2ca02c",
    "Semantic/Topical":      "#d62728",
    "Tokenization, Symbols": "#9467bd",
}

GROUPS      = ["early", "middle", "late"]
GROUP_LABELS = ["Early\n(L0-2)", "Middle\n(L3-7)", "Late\n(L8-11)"]
PERTS       = ["partialReverse", "localShuffle"]
PERT_LABELS = ["PartialReverse", "LocalShuffle"]

# ── Plot ──────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
fig.suptitle("Feature categories lost by perturbation and layer group\n(pilot, Gutenberg)", fontsize=13)

for ax, pert, pert_label in zip(axes, PERTS, PERT_LABELS):
    df_pert = df_lost[df_lost["perturbation"] == pert]

    bottoms = [0.0] * len(GROUPS)
    for cat in CATEGORIES:
        heights = []
        for g in GROUPS:
            df_g = df_pert[df_pert["group"] == g]
            total = len(df_g)
            count = (df_g["category"] == cat).sum()
            heights.append(count / total if total > 0 else 0)

        ax.bar(
            range(len(GROUPS)),
            heights,
            bottom=bottoms,
            color=COLORS[cat],
            label=cat,
            width=0.55,
        )
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    ax.set_title(f"\\textsc{{{pert_label}}}" if False else pert_label, fontsize=12)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUP_LABELS, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Proportion of features" if ax == axes[0] else "")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

# ── Legend ────────────────────────────────────────────────────────────────────

patches = [mpatches.Patch(color=COLORS[cat], label=cat) for cat in CATEGORIES]
fig.legend(
    handles=patches,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9,
    bbox_to_anchor=(0.5, -0.08),
)

plt.tight_layout(rect=[0, 0.08, 1, 1])
plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
print(f"Saved to {OUT_PATH}")
plt.show()
