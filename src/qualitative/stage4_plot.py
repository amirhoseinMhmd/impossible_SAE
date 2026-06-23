"""Plot human annotation category distributions as faceted stacked bar charts.

2 rows (datasets) × 3 columns (perturbations). Each panel shows 3 stacked bars
(layer groups), coloured by category.

Reads:   data/human_annotations.csv
Writes:  results/qualitative_annotator/qualitative_categories.png

Usage (from repo root):
    python src/qualitative/stage4_plot.py
    python src/qualitative/stage4_plot.py --set LOST
    python src/qualitative/stage4_plot.py --set RECOVERED
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent

ANNOT      = _ROOT / "data" / "human_annotations.csv"
OUTPUT_DIR = _ROOT / "results" / "qualitative_annotator"

CANONICAL = ["Syntactic", "Positional", "Punctuation", "Topical", "Lexical-semantic", "Artifact"]
NORMALIZE  = {c.lower(): c for c in CANONICAL}

GROUPS      = ["early", "middle", "late"]
GROUP_SHORT = ["Early", "Middle", "Late"]

PERT_LABELS = {
    "fullShuffle":    "Full Shuffle",
    "localShuffle":   "Local Shuffle",
    "partialReverse": "Partial Reverse",
}

DATASET_LABELS = {"bnc_spoken": "bnc_spoken", "gutenberg": "Gutenberg"}

CAT_COLORS = {
    "Syntactic":        "#4878d0",
    "Positional":       "#ee854a",
    "Punctuation":      "#6acc65",
    "Topical":          "#d65f5f",
    "Lexical-semantic": "#956cb4",
    "Artifact":         "#8c613c",
}


def _proportions(sub, g):
    grp   = sub[sub["layer_group"] == g]
    total = len(grp)
    return ({cat: (grp["category"] == cat).sum() / total if total else 0.0
             for cat in CANONICAL}, total)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="LOST", choices=["LOST", "RECOVERED", "both"])
    args = parser.parse_args()

    df = pd.read_csv(ANNOT)
    df["category"] = df["category"].str.lower().str.strip().map(NORMALIZE).fillna("Artifact")
    if "split" in df.columns:
        df = df[df["split"] == "test"]
    if args.set != "both":
        df = df[df["set"] == args.set]
    if df.empty:
        raise SystemExit("No rows after filtering.")

    datasets      = sorted(df["dataset"].unique())
    perturbations = sorted(df["perturbation"].unique())
    n_ds   = len(datasets)
    n_pert = len(perturbations)

    print(f"{len(df)} features | datasets: {datasets} | perturbations: {perturbations}")

    fig, axes = plt.subplots(n_ds, n_pert,
                             figsize=(4.0 * n_pert, 3.5 * n_ds),
                             squeeze=False, sharey=True)

    x = np.arange(len(GROUPS))

    for ri, ds in enumerate(datasets):
        for ci, pert in enumerate(perturbations):
            ax = axes[ri][ci]
            sub = df[(df["dataset"] == ds) & (df["perturbation"] == pert)]

            bottoms = np.zeros(len(GROUPS))
            x_labels = []
            for gi, g in enumerate(GROUPS):
                _, n = _proportions(sub, g)
                x_labels.append(f"{GROUP_SHORT[gi]}\n(n={n})")

            for cat in CANONICAL:
                heights = []
                for g in GROUPS:
                    props, _ = _proportions(sub, g)
                    heights.append(props[cat])
                heights = np.array(heights)
                ax.bar(x, heights, bottom=bottoms, color=CAT_COLORS[cat],
                       width=0.6, edgecolor="white", linewidth=0.5, label=cat)
                for xi, (h, b) in enumerate(zip(heights, bottoms)):
                    if h >= 0.07:
                        ax.text(xi, b + h / 2, f"{h:.0%}",
                                ha="center", va="center", fontsize=9,
                                color="white", fontweight="bold")
                bottoms += heights

            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, fontsize=11)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax.tick_params(axis="y", labelsize=10)
            ax.spines[["top", "right"]].set_visible(False)

            # column titles (perturbation) on top row only
            if ri == 0:
                ax.set_title(PERT_LABELS.get(pert, pert), fontsize=13, pad=6)
            # row labels (dataset) on left column only
            if ci == 0:
                ax.set_ylabel(DATASET_LABELS.get(ds, ds), fontsize=12)

    # shared legend below
    handles = [mpatches.Patch(color=CAT_COLORS[c], label=c) for c in CANONICAL]
    fig.legend(handles=handles, loc="lower center", ncol=len(CANONICAL),
               fontsize=11, bbox_to_anchor=(0.5, -0.04), frameon=False)

    fig.suptitle(f"SAE feature category proportions ({args.set})", fontsize=13, y=1.02)
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "qualitative_categories.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"Saved: {out}")


def main_punctuation():
    """Binary Punctuation vs Non-punctuation version of the category chart."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="LOST", choices=["LOST", "RECOVERED", "both"])
    args = parser.parse_args()

    df = pd.read_csv(ANNOT)
    df["category"] = df["category"].str.lower().str.strip().map(NORMALIZE).fillna("Artifact")
    if "split" in df.columns:
        df = df[df["split"] == "test"]
    if args.set != "both":
        df = df[df["set"] == args.set]
    if df.empty:
        raise SystemExit("No rows after filtering.")

    df["binary"] = df["category"].apply(lambda c: "Punctuation" if c == "Punctuation" else "Non-punctuation")

    datasets      = sorted(df["dataset"].unique())
    perturbations = sorted(df["perturbation"].unique())
    n_ds   = len(datasets)
    n_pert = len(perturbations)

    BINARY_COLORS = {"Punctuation": CAT_COLORS["Punctuation"], "Non-punctuation": "#adb5bd"}
    BINARY_ORDER  = ["Punctuation", "Non-punctuation"]

    print(f"{len(df)} features | datasets: {datasets} | perturbations: {perturbations}")

    fig, axes = plt.subplots(n_ds, n_pert,
                             figsize=(4.0 * n_pert, 3.5 * n_ds),
                             squeeze=False, sharey=True)

    x = np.arange(len(GROUPS))

    for ri, ds in enumerate(datasets):
        for ci, pert in enumerate(perturbations):
            ax = axes[ri][ci]
            sub = df[(df["dataset"] == ds) & (df["perturbation"] == pert)]

            x_labels = []
            for gi, g in enumerate(GROUPS):
                n = (sub["layer_group"] == g).sum()
                x_labels.append(f"{GROUP_SHORT[gi]}\n(n={n})")

            bottoms = np.zeros(len(GROUPS))
            for cat in BINARY_ORDER:
                heights = np.array([
                    (sub[sub["layer_group"] == g]["binary"] == cat).sum() /
                    max((sub["layer_group"] == g).sum(), 1)
                    for g in GROUPS
                ])
                ax.bar(x, heights, bottom=bottoms, color=BINARY_COLORS[cat],
                       width=0.6, edgecolor="white", linewidth=0.5, label=cat)
                for xi, (h, b) in enumerate(zip(heights, bottoms)):
                    if h >= 0.07:
                        ax.text(xi, b + h / 2, f"{h:.0%}",
                                ha="center", va="center", fontsize=9,
                                color="white", fontweight="bold")
                bottoms += heights

            ax.set_xticks(x)
            ax.set_xticklabels(x_labels, fontsize=11)
            ax.set_ylim(0, 1)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
            ax.tick_params(axis="y", labelsize=10)
            ax.spines[["top", "right"]].set_visible(False)

            if ri == 0:
                ax.set_title(PERT_LABELS.get(pert, pert), fontsize=13, pad=6)
            if ci == 0:
                ax.set_ylabel(DATASET_LABELS.get(ds, ds), fontsize=12)

    handles = [mpatches.Patch(color=BINARY_COLORS[c], label=c) for c in BINARY_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=11, bbox_to_anchor=(0.5, -0.04), frameon=False)

    fig.suptitle(f"SAE feature category proportions — Punctuation ({args.set})", fontsize=13, y=1.02)
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "qualitative_punctuation.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
    main_punctuation()
