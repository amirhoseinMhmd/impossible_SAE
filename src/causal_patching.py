"""Experiment 5 (causal): does re-activating LOST SAE features causally move the
observer's predictions back toward the Original?

For each sentence we:
  1. Run the Original text through the observer, cache clean next-token logits
     and the mean-pooled SAE feature activations at layer L  ->  set O.
  2. Run the Perturbed text, get corrupted logits and set I. LOST = O \\ I,
     with each lost feature's Original mean activation a_f.
  3. Re-run the Perturbed text while adding  sum_{f in LOST} a_f * W_dec[f]
     to blocks.L.hook_resid_pre at every non-marker position (broadcast
     steering, consistent with the sentence-level framing of the paper).
  4. Compare KL(corrupted || clean) vs KL(patched || clean) at the final
     position. Control: patch the same *number* of randomly chosen inactive
     features with magnitude-matched activations.

Reported per (dataset, perturbation, layer):
  KL_corrupted, KL_patched, KL_random-control, and the causal recovery
  fraction (KL_corr - KL_patch) / KL_corr.

If patching LOST features reduces divergence substantially more than the
random control, restored features causally contribute to representational
recovery -- upgrading the paper's correlational claim.

Usage (GPU recommended):
    python src/causal_patching.py --layers 3,6,9 --n 200
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sae_features import load_observer, load_sae, hook_for_layer, _build_keep_mask, _tokenizer
from config import RESULTS_DIR, THRESHOLD_VALUE

device = "cuda" if torch.cuda.is_available() else "cpu"

@torch.no_grad()
def run_with_cache_at(model, tokens, hook_name):
    """Forward pass returning (final-position logits, resid at hook)."""
    store = {}

    def grab(act, hook):
        store["resid"] = act.detach()

    logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, grab)])
    return logits[0, -1], store["resid"]


@torch.no_grad()
def run_patched(model, tokens, hook_name, delta, keep_mask):
    """Forward pass adding `delta` (d_model,) to resid_pre at kept positions."""

    def patch(act, hook):
        act[0, keep_mask] = act[0, keep_mask] + delta
        return act

    logits = model.run_with_hooks(tokens, fwd_hooks=[(hook_name, patch)])
    return logits[0, -1]


def mean_pool_feats(sae, resid, keep_mask):
    feats = sae.encode(resid)[0]              # (seq, d_sae)
    return feats[keep_mask].mean(0)           # (d_sae,)


def kl(p_logits, q_logits):
    return F.kl_div(F.log_softmax(q_logits, -1),
                    F.log_softmax(p_logits, -1),
                    log_target=True, reduction="sum").item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,6,9")
    ap.add_argument("--n", type=int, default=200, help="sentences per condition")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=f"{RESULTS_DIR}/causal_patching.csv")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    rng = np.random.default_rng(args.seed)

    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    observer = load_observer()

    rows = []
    for layer in layers:
        sae = load_sae(layer)
        hook = hook_for_layer(layer)
        W_dec = sae.W_dec.detach()            # (d_sae, d_model)

        for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
            g = g.sample(min(args.n, len(g)), random_state=args.seed)
            for _, r in g.iterrows():
                otoks = observer.to_tokens(str(r["original"]))
                itoks = observer.to_tokens(str(r["impossible"]))
                okeep = torch.tensor(_build_keep_mask(otoks[0].tolist()))
                ikeep = torch.tensor(_build_keep_mask(itoks[0].tolist()))
                if okeep.sum() == 0 or ikeep.sum() == 0:
                    continue

                clean_logits, oresid = run_with_cache_at(observer, otoks, hook)
                corr_logits, iresid = run_with_cache_at(observer, itoks, hook)

                ofeats = mean_pool_feats(sae, oresid, okeep)
                ifeats = mean_pool_feats(sae, iresid, ikeep)
                O = ofeats > THRESHOLD_VALUE
                I = ifeats > THRESHOLD_VALUE
                lost = torch.where(O & ~I)[0]
                if len(lost) == 0:
                    continue

                # steering vector from LOST features at Original magnitudes
                a = ofeats[lost]                                  # (k,)
                delta = (a[:, None] * W_dec[lost]).sum(0)         # (d_model,)

                # magnitude-matched random control from inactive features
                inactive = torch.where(~O & ~I)[0]
                ctrl = torch.as_tensor(
                    rng.choice(inactive.cpu().numpy(), size=len(lost), replace=False),
                    device=delta.device)
                delta_ctrl = (a[:, None] * W_dec[ctrl]).sum(0)

                patch_logits = run_patched(observer, itoks, hook, delta, ikeep)
                ctrl_logits = run_patched(observer, itoks, hook, delta_ctrl, ikeep)

                kl_corr = kl(clean_logits, corr_logits)
                kl_patch = kl(clean_logits, patch_logits)
                kl_ctrl = kl(clean_logits, ctrl_logits)
                rows.append((ds, pert, layer, r.name, len(lost),
                             kl_corr, kl_patch, kl_ctrl,
                             (kl_corr - kl_patch) / max(kl_corr, 1e-8),
                             (kl_corr - kl_ctrl) / max(kl_corr, 1e-8)))

        out = pd.DataFrame(rows, columns=[
            "dataset", "perturbation", "layer", "sentence_idx", "n_lost",
            "kl_corrupted", "kl_patched", "kl_control",
            "causal_recovery_frac", "control_recovery_frac"])
        out.to_csv(args.out, index=False)
        print(f"[layer {layer}] saved {len(out)} rows -> {args.out}")

    print(out.groupby(["dataset", "perturbation", "layer"])[
        ["causal_recovery_frac", "control_recovery_frac"]].median())


if __name__ == "__main__":
    main()
