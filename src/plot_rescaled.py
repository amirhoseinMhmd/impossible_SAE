"""Experiment 3 figure with Jaccard overlap rescaled per layer between the unrelated-sentence floor
and 1, so that layers with different SAE sparsity become comparable (reviewer point W6).

    rescaled J(L) = (J(L) - floor(L)) / (1 - floor(L)),   floor(L) = mean J(O, unrelated sentence)

The one-swap reference (Original with one adjacent word pair swapped) is drawn on the same scale.
WordHop excludes passthrough sentences. Reads dataset.csv and null_baselines.csv.

Usage:  RESULTS_DIR=results/N999_mean_joined python src/plot_rescaled.py
Output: <RESULTS_DIR>/figures/avg/exp3_rescaled.png (+ .csv with the plotted values)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR
from figure_style import COLORS, LABELS, MARKERS, STYLE

R = Path(RESULTS_DIR)
DATASETS = [("bnc_spoken", "bnc_spoken"), ("gutenberg", "Gutenberg")]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5df"


def main():
    d = pd.read_csv(R / "dataset.csv", usecols=["dataset", "perturbation", "layer",
                                               "is_passthrough", "J_orig_imp", "J_orig_rec"])
    d = d[~((d.perturbation == "wordHop") & d.is_passthrough)]
    nb = pd.read_csv(R / "null_baselines.csv")
    ref = nb.groupby(["dataset", "control", "layer"]).J_orig_ctrl.mean().unstack("control")
    floor = ref["other"]

    J = d.groupby(["dataset", "perturbation", "layer"])[["J_orig_imp", "J_orig_rec"]].mean()
    J = J.join(floor.rename("floor"), on=["dataset", "layer"])
    for c in ["J_orig_imp", "J_orig_rec"]:
        J[c + "_resc"] = (J[c] - J.floor) / (1 - J.floor)
    swap = ((ref["swap1"] - floor) / (1 - floor)).rename("swap_resc")
    out = R / "figures/avg/exp3_rescaled.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    J.join(swap, on=["dataset", "layer"]).round(4).to_csv(out.with_suffix(".csv"))
    plot_overlap(J, swap, out)


def plot_overlap(J, swap, out):
    """Plot GPT-2 or Gemma with identical scales, colors and endpoint labels."""
    last = J.index.get_level_values("layer").max()
    plt.rcParams.update({**STYLE, "font.size": 10, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 2, figsize=(7.55, 4.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.835, bottom=.14, top=.92, wspace=.61, hspace=.18)
    rows = [("J_orig_imp_resc", r"Perturbed  $\widetilde{J}(O,I)$"),
            ("J_orig_rec_resc", r"Recovered  $\widetilde{J}(O,R)$")]
    for i, (col, ylab) in enumerate(rows):
        for k, (ds, ds_name) in enumerate(DATASETS):
            ax = axes[i, k]
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.axhline(0, color=MUTED, linewidth=0.8)
            s = swap.loc[ds]
            ax.plot(s.index, s.values, color=MUTED, linestyle="--", linewidth=1.5)
            ends = [[s.values[-1], "one swap", MUTED]]
            for p, name in LABELS.items():
                y = J.loc[(ds, p), col]
                ax.plot(y.index, y.values, color=COLORS[p], linewidth=2, marker=MARKERS[p],
                        markersize=3.5, markeredgecolor="white", markeredgewidth=0.6)
                ends.append([y.values[-1], name, COLORS[p]])
            # Keep true endpoints fixed. Spread labels in order and connect them
            # to the curves, including the nearly coincident shuffle endpoints.
            ends.sort()
            gap = .105
            positions = []
            for yv, _, _ in ends:
                positions.append(max(yv, positions[-1] + gap if positions else 0))
            positions[-1] = min(positions[-1], .96)
            for j in range(len(positions) - 2, -1, -1):
                positions[j] = min(positions[j], positions[j+1] - gap)
            for (yv, name, color), pos in zip(ends, positions):
                ax.plot([last * 1.015, last * 1.075], [yv, pos], lw=1, color=color, clip_on=False)
                ax.text(last * 1.095, pos, name, va="center", fontsize=9.4,
                        color=MUTED if color == MUTED else INK)
            ax.set_xlim(-last * .02, last * 1.02)
            ax.set_ylim(-0.05, 1.02)
            ax.set_xticks([*range(0, last - 1, 2 if last == 11 else 5), last])
            if i == 0:
                ax.set_title(ds_name, fontsize=11, color=INK)
            if i == 1:
                ax.set_xlabel("Residual stream layer", fontsize=10.5)
            if k == 0:
                ax.set_ylabel(ylab, fontsize=10.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
