"""Figure for Experiment 5: dose-response of the `both` intervention (re-add Lost +
remove Noise) vs a norm-matched random direction, per layer and perturbation.

Usage:  python src/plot_causal.py [--csv results/N999_mean/causal_patching_v21.csv]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR

PERT_PALETTE = {"wordHop": "#2ca02c", "partialReverse": "#1f77b4",
                "localShuffle": "#ff7f0e", "fullShuffle": "#d62728"}
PERT_LABELS = {"wordHop": "Word Hop", "partialReverse": "Partial Reverse",
               "localShuffle": "Local Shuffle", "fullShuffle": "Full Shuffle"}

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=f"{RESULTS_DIR}/causal_patching_v21.csv")
ap.add_argument("--out", default="report/exp5_dose_response.png")
args = ap.parse_args()

df = pd.read_csv(args.csv)
w = df.pivot_table(index=["perturbation", "layer", "sentence_idx", "dataset"],
                   columns="intervention", values="gap_rep")
w = w.dropna(subset=["none"])
alphas = sorted({float(c.split("_a")[1]) for c in w.columns if c.startswith("both_a")} | {1.0})


def col(prefix, a):
    return prefix if a == 1.0 else f"{prefix}_a{a:g}"


def med_ci(x, n=2000, seed=0):
    x = np.asarray(x.dropna())
    m = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return np.median(x), *np.percentile(m, [2.5, 97.5])


fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for ax, layer in zip(axes, [3, 6, 9]):
    for pt, color in PERT_PALETTE.items():
        sub = w.xs((pt, layer), level=("perturbation", "layer"))
        for prefix, ls, marker in (("both", "-", "o"), ("ctrl_dir_both", "--", "s")):
            stats = np.array([med_ci(1 - sub[col(prefix, a)] / sub["none"]) for a in alphas])
            ax.plot(alphas, stats[:, 0], color=color, linestyle=ls, marker=marker,
                    markersize=3.5, linewidth=1.8,
                    label=PERT_LABELS[pt] if prefix == "both" else None)
            ax.fill_between(alphas, stats[:, 1], stats[:, 2], color=color, alpha=0.12, linewidth=0)
    ax.axhline(0, color="grey", linestyle=":", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(alphas)
    ax.set_xticklabels([f"{a:g}" for a in alphas])
    ax.set_xlabel(r"steering scale $\alpha$")
    ax.set_title(f"Layer {layer}")
axes[0].set_ylabel("median restoration of observer state")
axes[0].legend(fontsize=8, loc="lower left")
handles = [plt.Line2D([], [], color="k", linestyle="-", marker="o", markersize=3.5),
           plt.Line2D([], [], color="k", linestyle="--", marker="s", markersize=3.5)]
axes[1].legend(handles, ["SAE feature delta (Both)", "random direction, same norm"],
               fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig(args.out, dpi=200, bbox_inches="tight")
print("saved", args.out)
