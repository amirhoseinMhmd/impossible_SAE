"""Experiment 3 figure with Jaccard overlap rescaled per layer between the unrelated-sentence floor
and 1, so that layers with different SAE sparsity become comparable (reviewer point W6).

    rescaled J(L) = (J(L) - floor(L)) / (1 - floor(L)),   floor(L) = mean J(O, unrelated sentence)

The one-swap reference (Original with one adjacent word pair swapped) is drawn on the same scale.
WordHop excludes passthrough sentences. Reads dataset.csv and null_baselines.csv.

Usage:  python src/plot_rescaled.py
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

R = Path(RESULTS_DIR)
PERTS = [("wordHop", "WordHop"), ("partialReverse", "PartialReverse"),
         ("localShuffle", "LocalShuffle"), ("fullShuffle", "FullShuffle")]
COLORS = {"wordHop": "#2a78d6", "partialReverse": "#eb6834",        # categorical slots 1-4,
          "localShuffle": "#1baf7a", "fullShuffle": "#eda100"}       # validated (dataviz skill)
MARKERS = {"wordHop": "o", "partialReverse": "s", "localShuffle": "^", "fullShuffle": "D"}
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
    J.join(swap, on=["dataset", "layer"]).round(4).to_csv(R / "figures/avg/exp3_rescaled.csv")

    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True, sharey=True)
    rows = [("J_orig_imp_resc", "Perturbed: rescaled $J(O,I)$"),
            ("J_orig_rec_resc", "Recovered: rescaled $J(O,R)$")]
    for i, (col, ylab) in enumerate(rows):
        for k, (ds, ds_name) in enumerate(DATASETS):
            ax = axes[i, k]
            ax.grid(axis="y", color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            ax.axhline(0, color=MUTED, linewidth=0.8)
            s = swap.loc[ds]
            ax.plot(s.index, s.values, color=MUTED, linestyle="--", linewidth=1.5)
            ends = [[s.values[-1], "one swap", MUTED]]
            for p, name in PERTS:
                y = J.loc[(ds, p), col]
                ax.plot(y.index, y.values, color=COLORS[p], linewidth=2, marker=MARKERS[p],
                        markersize=3.5, markeredgecolor="white", markeredgewidth=0.6)
                ends.append([y.values[-1], name, INK])
            # direct labels at the line ends, nudged apart so they never overlap
            ends.sort()
            for j in range(1, len(ends)):
                ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.065)
            for yv, name, color in ends:
                ax.annotate(name, (11, yv), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=color)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_xlim(-0.3, 11.3)
            ax.set_ylim(-0.05, 1.02)
            ax.set_xticks(range(0, 12, 2))
            if i == 0:
                ax.set_title(ds_name, fontsize=9.5, color=INK)
            if i == 1:
                ax.set_xlabel("Residual stream layer")
            if k == 0:
                ax.set_ylabel(ylab, fontsize=8.5)
    fig.tight_layout(w_pad=4.5)
    out = R / "figures/avg/exp3_rescaled.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
