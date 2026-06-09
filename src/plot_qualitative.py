from pathlib import Path
import argparse

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# CLI 
parser = argparse.ArgumentParser(description="Plot qualitative SAE feature categories.")
parser.add_argument(
    "--source", choices=["manual", "ai"], default="manual",
    help="Which annotations to plot: 'manual' (default) or 'ai' (ai_category column).",
)
args = parser.parse_args()

RUN_DIR      = Path("results/N999_mean")
_suffix      = "_ai" if args.source == "ai" else ""
OUT_PATH     = RUN_DIR / "figures" / f"qualitative_categories{_suffix}.pdf"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Category normalisation

CATEGORY_MAP = {
    # ── New BNC 6-category system (identity) ──────────────────────────────────
    "Punctuation":       "Punctuation",
    "Positional":        "Positional",
    "Syntactic":         "Syntactic",
    "Topical":           "Topical",
    "Lexical-semantic":  "Lexical-semantic",
    "Artifact":          "Artifact",
    # ── Old Gutenberg categories ───────────────────────────────────────────────
    "Positional/Structural":   "Positional",
    "Semantic/Topical":        "Topical",
    "Tokenization, Symbols":   "Artifact",
    # ── Old BNC / shared categories ───────────────────────────────────────────
    "Discourse":               "Lexical-semantic",
    "Discourse/Semantic":      "Lexical-semantic",
    "Discourse/Structural":    "Positional",
    "Conversational":          "Lexical-semantic",
    "Topical/Semantic":        "Topical",
    "Structural/Topical":      "Topical",
    "Structural/Semantic":     "Topical",
    "Named Entity":            "Topical",
    "Named Entity/Noise":      "Artifact",
    "Named Entity/Structural": "Positional",
    "Structural":              "Positional",
    "Structural/Noise":        "Artifact",
    "Artifact/Noise":          "Artifact",
    "Mixed/Unclear":           "Artifact",
    "Semantic":                "Lexical-semantic",
}

CANONICAL = [
    "Syntactic",        # grammatical role or construction type
    "Positional",       # token position in sentence/text structure
    "Punctuation",      # specific punctuation characters
    "Topical",          # content domain or register
    "Lexical-semantic", # shared meaning property across tokens
    "Artifact",         # tokenization noise, no interpretable pattern
]

COLORS = {
    "Syntactic":        "#2ca02c",   
    "Positional":       "#ff7f0e",   
    "Punctuation":      "#ffbb78",   
    "Topical":          "#d62728",   
    "Lexical-semantic": "#9467bd",  
    "Artifact":         "#c7c7c7",   
}

GROUPS        = ["early", "middle", "late"]
GROUP_LABELS  = ["Early\n(L0-2)", "Middle\n(L3-7)", "Late\n(L8-11)"]
DATASETS      = ["gutenberg", "bnc_spoken"]
DATASET_LABELS = ["Gutenberg", "BNC Spoken"]
PERTS         = ["partialReverse", "localShuffle"]
PERT_LABELS   = ["PartialReverse", "LocalShuffle"]


# Load data

manual_path = RUN_DIR / "qualitative.csv"
if not manual_path.exists():
    raise RuntimeError(f"qualitative.csv not found at {manual_path}")

df_all = pd.read_csv(manual_path)

# Pick the right annotation column
category_col = "ai_category" if args.source == "ai" else "category"
if category_col not in df_all.columns:
    print(f"Error: column '{category_col}' not found in qualitative.csv.")
    print("Run qualitative_ai.py first to generate AI annotations.")
    raise SystemExit(1)

df_all["category_norm"] = df_all[category_col].map(CATEGORY_MAP).fillna("Artifact")
print(f"Loaded {len(df_all)} rows from qualitative.csv  [source: {args.source}]")

# LOST features only, one row per unique feature per (dataset, perturbation, group)
df_lost = (
    df_all[df_all["set"] == "LOST"]
    .drop_duplicates(subset=["feature_id", "dataset", "perturbation", "group"])
    .copy()
)

print(f"Total LOST features for plotting: {len(df_lost)}")

# Plot 

fig, axes = plt.subplots(
    len(DATASETS), len(PERTS),
    figsize=(10, 7),
    sharey=True,
    sharex=True,
)
source_label = "AI annotations" if args.source == "ai" else "manual annotations"
fig.suptitle(
    f"SAE feature categories lost by perturbation and layer group  ({source_label})",
    fontsize=12, y=1.01,
)

for row, (dataset, ds_label) in enumerate(zip(DATASETS, DATASET_LABELS)):
    for col, (pert, pert_label) in enumerate(zip(PERTS, PERT_LABELS)):
        ax = axes[row][col]

        df_sub = df_lost[
            (df_lost["dataset"]      == dataset) &
            (df_lost["perturbation"] == pert)
        ]

        bottoms = [0.0] * len(GROUPS)
        for cat in CANONICAL:
            heights = []
            for g in GROUPS:
                df_g  = df_sub[df_sub["group"] == g]
                total = len(df_g)
                count = (df_g["category_norm"] == cat).sum()
                heights.append(count / total if total > 0 else 0.0)
            ax.bar(
                range(len(GROUPS)),
                heights,
                bottom=bottoms,
                color=COLORS[cat],
                label=cat,
                width=0.55,
            )
            bottoms = [b + h for b, h in zip(bottoms, heights)]

        # Annotate each bar with total n
        for xi, g in enumerate(GROUPS):
            n = len(df_sub[df_sub["group"] == g])
            ax.text(xi, 1.02, f"n={n}", ha="center", va="bottom",
                    fontsize=7.5, color="#555555")

        if row == 0:
            ax.set_title(pert_label, fontsize=11, pad=8)
        if col == 0:
            ax.set_ylabel(ds_label + "\n\nProportion of LOST features",
                          fontsize=10)

        ax.set_xticks(range(len(GROUPS)))
        ax.set_xticklabels(GROUP_LABELS, fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

# Legend

patches = [mpatches.Patch(color=COLORS[c], label=c) for c in CANONICAL]
fig.legend(
    handles=patches,
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=9,
    bbox_to_anchor=(0.5, -0.06),
)

plt.tight_layout(rect=[0, 0.1, 1, 1])
plt.savefig(OUT_PATH, bbox_inches="tight")
png_path = OUT_PATH.with_suffix(".png")
plt.savefig(png_path, dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_PATH}")
print(f"Saved: {png_path}")
