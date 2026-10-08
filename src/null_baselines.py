"""Null baselines for the SAE Jaccard curves.

Question: is the depth-wise fall of J(O, .) (and the size of J(O,I)) specific to
locality-violating perturbations, or does ANY small edit produce it? We encode the
Original sentences and three reference texts through the same observer / SAE pipeline
and record J(O, control) per layer:

  swap1  one random adjacent-word swap       (the mildest possible reordering)
  drop1  one random word deleted             (content change, order preserved)
  other  a different sentence from the same dataset with similar length
         (the floor: features shared by unrelated text of that length)

Sentence-level features are built exactly as in the main pipeline: resid_pre, per-layer
jb SAE, mean pool over non-BOS positions, active = pooled activation > THRESHOLD_VALUE.
Nothing is trained or fine-tuned.

Usage (GPU recommended, CPU works for small --n):
    python src/null_baselines.py --n 300
Output: results/N{n}_{pool}/null_baselines.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sae_features import load_observer, load_sae, hook_for_layer, _build_keep_mask, device
from config import RESULTS_DIR, THRESHOLD_VALUE, SAE_LAYERS

DEFAULT_OUT = f"{RESULTS_DIR}/null_baselines.csv"


def swap_adjacent(words, rng):
    if len(words) < 2:
        return None
    i = int(rng.integers(0, len(words) - 1))
    out = list(words)
    out[i], out[i + 1] = out[i + 1], out[i]
    return None if out == words else out


def drop_word(words, rng):
    if len(words) < 3:
        return None
    i = int(rng.integers(0, len(words)))
    return words[:i] + words[i + 1:]


def pick_other(rng, lengths, idx, tol=2):
    cand = np.where(np.abs(lengths - lengths[idx]) <= tol)[0]
    cand = cand[cand != idx]
    return int(rng.choice(cand)) if len(cand) else None


@torch.no_grad()
def active_sets(observer, saes, text):
    """{layer: set of active feature ids}, one observer pass for all layers."""
    toks = observer.to_tokens(text)
    keep = _build_keep_mask(toks[0].tolist()).to(device)
    if keep.sum() == 0:
        return None
    hooks = [hook_for_layer(L) for L in saes]
    _, cache = observer.run_with_cache(toks, names_filter=hooks)
    out = {}
    for L, sae in saes.items():
        feats = sae.encode(cache[hook_for_layer(L)])[0][keep].mean(0)
        out[L] = set(torch.where(feats > THRESHOLD_VALUE)[0].tolist())
    return out


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="original sentences per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv", usecols=["dataset", "original"])
    observer = load_observer()
    saes = {L: load_sae(L) for L in SAE_LAYERS}
    rows = []
    for ds, g in surface.groupby("dataset"):
        origs = g["original"].drop_duplicates().astype(str).tolist()
        origs = [o for o in origs if len(o.split()) >= 3]
        sel = rng.choice(len(origs), size=min(args.n, len(origs)), replace=False)
        lengths = np.array([len(o.split()) for o in origs])
        for k, i in enumerate(sel):
            words = origs[i].split()
            controls = {"swap1": swap_adjacent(words, rng), "drop1": drop_word(words, rng)}
            controls = {c: " ".join(w) for c, w in controls.items() if w}
            j = pick_other(rng, lengths, i)
            if j is not None:
                controls["other"] = origs[j]
            O = active_sets(observer, saes, origs[i])
            if O is None:
                continue
            for name, text in controls.items():
                C = active_sets(observer, saes, text)
                if C is None:
                    continue
                for L in saes:
                    rows.append((ds, int(i), L, name, jaccard(O[L], C[L]),
                                 len(O[L] - C[L]), len(C[L] - O[L]), len(origs[i].split())))
            if (k + 1) % 50 == 0:
                print(f"[{ds}] {k + 1}/{len(sel)}", flush=True)
                pd.DataFrame(rows, columns=COLS).to_csv(args.out, index=False)
    pd.DataFrame(rows, columns=COLS).to_csv(args.out, index=False)
    df = pd.read_csv(args.out)
    print(df.groupby(["dataset", "control", "layer"])["J_orig_ctrl"].median().unstack().round(3))


COLS = ["dataset", "orig_id", "layer", "control", "J_orig_ctrl", "n_lost", "n_noise", "orig_wlen"]

if __name__ == "__main__":
    main()
