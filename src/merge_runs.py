"""Combine the PartialReverse rows of the joined-text run with the other perturbations.

The GPU experiments below were repeated on joined text for PartialReverse only, because the text of
the other perturbations is identical in both runs (see src/join_perturbed.py). This script takes
PartialReverse from results/N999_mean_joined and everything else from results/N999_mean.

Run from the repository root:  python src/merge_runs.py
Outputs (results/N999_mean_joined):
    causal_patching_v21_merged.csv, causal_controls_merged.csv, oracle_decomposition_merged.csv
"""
import argparse
from pathlib import Path

import pandas as pd

NAMES = ("causal_patching_v21", "causal_controls", "oracle_decomposition")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spaced", type=Path, default=Path("results/N999_mean"))
    ap.add_argument("--joined", type=Path, default=Path("results/N999_mean_joined"))
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: --joined)")
    args = ap.parse_args()
    out = args.out or args.joined
    for name in NAMES:
        spaced = pd.read_csv(args.spaced / f"{name}.csv")
        joined = pd.read_csv(args.joined / f"{name}.csv")
        merged = pd.concat([spaced[spaced.perturbation != "partialReverse"],
                            joined[joined.perturbation == "partialReverse"]], ignore_index=True)
        merged.to_csv(out / f"{name}_merged.csv", index=False)
        print(f"{name}_merged.csv:", merged.perturbation.value_counts().to_dict())
