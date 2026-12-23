"""Null calibration for recovery rate and contamination rate.

Reviewer question: what recovery / contamination would a text that is *not* a genuine
recovery obtain? Without a reference, a recovery rate of 0.24 (FullShuffle, Gutenberg)
cannot be interpreted. For every sentence we keep O and I fixed (so Lost and Noise are
unchanged) and replace the Recovered text R by four alternatives:

  recovered   the real recovery-model output (reproduces the main-text numbers)
  perturbed   R = I, the Perturbed input itself (recovers nothing, keeps all Noise)
  swap1       R = the Original with one adjacent word pair swapped (near-perfect recovery)
  unrelated   R = a different Original sentence of the same dataset, within 2 words in
              length (what shared common features alone yield; the chance level)

Besides recovery and contamination we record the share of R's active features that are in
neither O nor I (`novel_frac`), which the main metrics never measure: a generic or verbose
output can reactivate Lost features at no cost, and features new in R are the missing
precision-style counterpart.

Sentence-level feature sets are built exactly as in the main pipeline (resid_pre, per-layer
jb SAE, mean pool over non-BOS and non-marker positions, active = pooled value > 0.01).

Usage (GPU recommended; --n 100 runs on CPU in a few minutes per condition):
    python src/null_calibration.py --n 200
    python src/null_calibration.py --summarize
Output: results/N{n}_{pool}/null_calibration.csv  (long format, one row per
sentence x layer x reference).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sae_features import load_observer, load_sae
from config import RESULTS_DIR, SAE_LAYERS
from null_baselines import active_sets, swap_adjacent, pick_other

DEFAULT_OUT = f"{RESULTS_DIR}/null_calibration.csv"
COLS = ["dataset", "perturbation", "sentence_idx", "layer", "ref",
        "recovery_rate", "contamination_rate", "novel_frac", "n_R", "J_OR"]


def rates(O, I, R):
    """Recovery, contamination, novel fraction, |R| and J(O,R) for one layer."""
    lost, noise = O - I, I - O
    if not lost or not noise:
        return None                      # same exclusion rule as the main analysis
    union = O | R
    return (len(lost & R) / len(lost),
            len(noise & R) / len(noise),
            len(R - (O | I)) / len(R) if R else np.nan,
            len(R),
            len(O & R) / len(union) if union else np.nan)


def run(args):
    rng = np.random.default_rng(args.seed)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(SAE_LAYERS)
    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    observer = load_observer()
    saes = {L: load_sae(L) for L in layers}

    # pool of unrelated candidates: all Originals of the dataset
    pools = {ds: g["original"].drop_duplicates().astype(str).tolist()
             for ds, g in surface.groupby("dataset")}
    pool_len = {ds: np.array([len(t.split()) for t in v]) for ds, v in pools.items()}

    rows, done = [], 0
    for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
        if args.perturbations and pert not in args.perturbations.split(","):
            continue
        g = g.sample(min(args.n, len(g)), random_state=args.seed)
        for sid, r in g.iterrows():
            orig, imp, rec = str(r["original"]), str(r["impossible"]), str(r["recovered"])
            O, I, R = (active_sets(observer, saes, t) for t in (orig, imp, rec))
            if O is None or I is None or R is None:
                continue
            refs = {"recovered": R, "perturbed": I}
            sw = swap_adjacent(orig.split(), rng)
            if sw is not None:
                S = active_sets(observer, saes, " ".join(sw))
                if S is not None:
                    refs["swap1"] = S
            # unrelated: a different Original, similar length (also not the sentence itself)
            lens, pool = pool_len[ds], pools[ds]
            own = pool.index(orig) if orig in pool else -1
            j = pick_other(rng, lens, own if own >= 0 else int(rng.integers(len(pool))))
            if j is not None:
                U = active_sets(observer, saes, pool[j])
                if U is not None:
                    refs["unrelated"] = U
            for L in layers:
                for name, F in refs.items():
                    out = rates(O[L], I[L], F[L])
                    if out is not None:
                        rows.append((ds, pert, int(sid), L, name, *out))
            done += 1
            if done % 50 == 0:
                print(f"[{ds}/{pert}] {done} sentences", flush=True)
                pd.DataFrame(rows, columns=COLS).to_csv(args.out, index=False)
    pd.DataFrame(rows, columns=COLS).to_csv(args.out, index=False)
    print(f"saved {len(rows)} rows -> {args.out}")


def summarize(args):
    df = pd.read_csv(args.out)
    # average over layers per sentence first (as in the main text), then take medians
    s = (df.groupby(["dataset", "perturbation", "ref", "sentence_idx"])
           [["recovery_rate", "contamination_rate", "novel_frac", "J_OR"]].mean().reset_index())
    order = ["recovered", "swap1", "unrelated", "perturbed"]
    for metric, label in [("recovery_rate", "RECOVERY RATE"), ("contamination_rate", "CONTAMINATION RATE"),
                          ("novel_frac", "NOVEL FRACTION of R (features in neither O nor I)"),
                          ("J_OR", "J(O, R)")]:
        t = s.groupby(["dataset", "perturbation", "ref"])[metric].median().unstack("ref")
        t = t[[c for c in order if c in t.columns]].round(2)
        print(f"\n=== median {label}, layers averaged ===")
        print(t.to_string())
    n = s.groupby(["dataset", "perturbation"]).sentence_idx.nunique()
    print("\nsentences per condition (after the |Lost|,|Noise| > 0 rule):")
    print(n.to_string())
    # headroom: real recovery minus the chance level
    rr = s.pivot_table(index=["dataset", "perturbation", "sentence_idx"], columns="ref", values="recovery_rate")
    if {"recovered", "unrelated"} <= set(rr.columns):
        d = (rr["recovered"] - rr["unrelated"]).dropna()
        print("\nmedian (recovered - unrelated) recovery rate per condition:")
        print(d.groupby(level=["dataset", "perturbation"]).median().round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="sentences per (dataset, perturbation)")
    ap.add_argument("--layers", default="", help="comma list; default = all 12")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturbations", default=None,
                    help="comma-separated subset of perturbations to run (default: all)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if not a.summarize:
        run(a)
    summarize(a)
