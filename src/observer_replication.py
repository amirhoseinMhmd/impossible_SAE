"""Experiment 6 (generalization): replicate the SAE feature-recovery analysis
with a *different* observer model + SAE family.

The recovery models stay fixed (their outputs are already in surface.csv);
only the observer that reads Original / Perturbed / Recovered text changes.
If recovery/contamination/Jaccard patterns replicate under a different
architecture and SAE family, the findings are not GPT-2- or
gpt2-small-res-jb-specific -- addressing the single-model limitation.

Default: Pythia-70M-deduped with its SAELens residual SAEs. Alternatives
(pass via CLI):
    --model pythia-160m-deduped --release pythia-160m-deduped-res-sm   (if available)
    --model gemma-2-2b --release gemma-scope-2b-pt-res-canonical \
        --hook-template "layer_{layer}/width_16k/canonical"

Usage:
    python src/observer_replication.py --layers 0,2,4 --n 500
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR
from config import RESULTS_DIR, THRESHOLD_VALUE
from keep_mask import marker_sequences

device = "cuda" if torch.cuda.is_available() else "cpu"
MARKERS = [MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR]


def build_keep_mask(tok_ids, marker_seqs):
    keep = [True] * len(tok_ids)
    keep[0] = False  # BOS
    for seq in marker_seqs:
        n = len(seq)
        for i in range(len(tok_ids) - n + 1):
            if tuple(tok_ids[i:i + n]) == seq:
                for j in range(i, i + n):
                    keep[j] = False
    return torch.tensor(keep)


@torch.no_grad()
def feature_set(model, sae, hook, text, marker_seqs):
    toks = model.to_tokens(str(text))
    if toks.shape[1] < 2:
        return None
    store = {}
    model.run_with_hooks(
        toks,
        fwd_hooks=[(hook, lambda activation, hook: store.update(r=activation.detach()))],
    )
    keep = build_keep_mask(toks[0].tolist(), marker_seqs).to(store["r"].device)
    if keep.sum() == 0:
        return None
    feats = sae.encode(store["r"])[0][keep].mean(0)   # sentence-level mean pool
    return set(torch.where(feats > THRESHOLD_VALUE)[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pythia-70m-deduped")
    ap.add_argument("--release", default="pythia-70m-deduped-res-sm")
    ap.add_argument("--hook-template", default="blocks.{layer}.hook_resid_post")
    ap.add_argument("--layers", default="0,2,4")
    ap.add_argument("--n", type=int, default=500, help="sentences per condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturbations", default=None,
                    help="comma-separated subset of perturbations to run (default: all)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    out_path = args.out or f"{RESULTS_DIR}/observer_replication_{args.model}.csv"

    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    model = HookedTransformer.from_pretrained(args.model).to(device).eval()
    marker_seqs = marker_sequences(model.tokenizer)   # bare and after-a-space forms (see keep_mask.py)

    rows = []
    for layer in layers:
        hook = args.hook_template.format(layer=layer)
        result = SAE.from_pretrained(release=args.release, sae_id=hook)
        sae = (result[0] if isinstance(result, tuple) else result).to(device)

        for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
            if args.perturbations and pert not in args.perturbations.split(","):
                continue
            g = g.sample(min(args.n, len(g)), random_state=args.seed)
            for _, r in g.iterrows():
                O = feature_set(model, sae, hook, r["original"], marker_seqs)
                I = feature_set(model, sae, hook, r["impossible"], marker_seqs)
                R = feature_set(model, sae, hook, r["recovered"], marker_seqs)
                if O is None or I is None or R is None:
                    continue
                lost, noise = O - I, I - O
                union_oi, union_or = O | I, O | R
                rows.append((
                    ds, pert, layer, r.name,
                    len(lost & R) / len(lost) if lost else np.nan,
                    len(noise & R) / len(noise) if noise else np.nan,
                    len(O & I) / len(union_oi) if union_oi else np.nan,
                    len(O & R) / len(union_or) if union_or else np.nan,
                ))

        pd.DataFrame(rows, columns=[
            "dataset", "perturbation", "layer", "sentence_idx",
            "recovery_rate", "contamination_rate", "J_orig_imp", "J_orig_rec",
        ]).to_csv(out_path, index=False)
        print(f"[layer {layer}] saved -> {out_path}")

    df = pd.read_csv(out_path)
    print(df.groupby(["dataset", "perturbation"])[
        ["recovery_rate", "contamination_rate", "J_orig_imp", "J_orig_rec"]].median())


if __name__ == "__main__":
    main()
