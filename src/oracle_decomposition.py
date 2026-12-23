"""Experiment 5, reviewer point W3: why does Both restore less than the Oracle, and is the
state metric driven by a few massive residual dimensions?

1. Exact decomposition of the Oracle at the intervention layer.
   The SAE decoder is affine, x(t) = W_dec^T a(t) + b_dec + e(t), so after mean pooling over
   the kept positions  x_bar = W_dec^T a_bar + b_dec + e_bar,  and

     Oracle = x_bar_O - x_bar_I = W_dec^T (a_bar_O - a_bar_I) + (e_bar_O - e_bar_I).

   Splitting the features by the binarized sets (threshold as in the paper) gives five parts
   that sum to the Oracle exactly (b_dec cancels):
     lost     features in O \\ I        (a_bar_O - a_bar_I) restricted to them
     noise    features in I \\ O
     shared   features in O & I         magnitude changes, untouched by the paper's interventions
     sub      features in neither set   below-threshold changes
     err      e_bar_O - e_bar_I         the SAE reconstruction error
   `recon_err` = ||sum of parts - Oracle|| / ||Oracle|| checks this (should be ~1e-6).
   `proj_<part>` = <part, Oracle> / ||Oracle||^2; these shares sum to 1.

   Note the paper's Lost vector adds a_bar_O on O \\ I, while the `lost` part adds
   a_bar_O - a_bar_I (I can be active below threshold); `paper_both` is the paper's Both.

2. Each part is propagated alone (`only_<part>`) and the Oracle is propagated without it
   (`drop_<part>`); effects need not add up because the layers after L are nonlinear.
   `sae_all` = Oracle - err (the SAE's own reconstruction of the Oracle).

3. Every run is scored against the clean Original run with four alignment-free metrics:
     gap_l2   L2 between mean-pooled blocks.11.hook_resid_post (the paper's Delta_state)
     gap_cos  1 - cosine of the same mean-pooled vectors
     gap_ln   L2 between mean-pooled ln_final outputs (after the final LayerNorm, the space the
              unembedding reads)
     kl_bag   KL between position-averaged next-token distributions (the paper's Delta_bag)
   For the unsteered Perturbed run, `top3_share` is the share of gap_l2^2 that falls on the
   three largest-|difference| dimensions (massive-activation check), and `top3_dims` names them.

Usage:
    python src/oracle_decomposition.py --layers 3,6,9 --n 200
    python src/oracle_decomposition.py --summarize
Output: results/N999_mean/oracle_decomposition.csv (long format, one row per run)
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

from keep_mask import _build_keep_mask
from config import RESULTS_DIR, THRESHOLD_VALUE

DEFAULT_OUT = f"{RESULTS_DIR}/oracle_decomposition.csv"
PARTS = ("lost", "noise", "shared", "sub", "err")
METRICS = ("gap_l2", "gap_cos", "gap_ln", "kl_bag")


@torch.no_grad()
def run_model(model, tokens, hook, keep, delta=None):
    """One pass, optionally adding `delta` (d_model,) at the kept positions of `hook`.
    Returns logits (seq, V), resid at `hook` before patching, final resid, ln_final output."""
    final_hook = f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"
    store = {}

    def patch(act, hook):
        store["pre"] = act[0].detach().clone()
        if delta is not None:
            act = act.clone()
            act[0, keep] = act[0, keep] + delta
        return act

    def grab(name):
        def f(act, hook):
            store[name] = act[0].detach()
        return f

    logits = model.run_with_hooks(tokens, fwd_hooks=[
        (hook, patch), (final_hook, grab("final")), ("ln_final.hook_normalized", grab("ln"))])
    return logits[0], store["pre"], store["final"], store["ln"]


def state(logits, final, ln, keep):
    return dict(final=final[keep].mean(0), ln=ln[keep].mean(0),
                bag=torch.log(F.softmax(logits[keep], -1).mean(0) + 1e-12))


def scores(ref, cur):
    a, b = ref["final"], cur["final"]
    return dict(gap_l2=(a - b).norm().item(),
                gap_cos=1 - F.cosine_similarity(a, b, dim=0).item(),
                gap_ln=(ref["ln"] - cur["ln"]).norm().item(),
                kl_bag=(ref["bag"].exp() * (ref["bag"] - cur["bag"])).sum().item())


@torch.no_grad()
def decompose(sae, pre, keep):
    """Mean-pooled SAE code and mean-pooled reconstruction error over kept positions."""
    acts = sae.encode(pre[None])[0]
    err = pre - sae.decode(acts[None])[0]
    return acts[keep].mean(0), err[keep].mean(0)


@torch.no_grad()
def process_sentence(model, sae, hook, otext, itext):
    otoks, itoks = model.to_tokens(otext), model.to_tokens(itext)
    dev = otoks.device
    okeep = _build_keep_mask(otoks[0].tolist()).to(dev)
    ikeep = _build_keep_mask(itoks[0].tolist()).to(dev)
    if okeep.sum() == 0 or ikeep.sum() == 0:
        return None

    olog, opre, ofin, oln = run_model(model, otoks, hook, okeep)
    ilog, ipre, ifin, iln = run_model(model, itoks, hook, ikeep)
    ref = state(olog, ofin, oln, okeep)

    a_o, e_o = decompose(sae, opre, okeep)
    a_i, e_i = decompose(sae, ipre, ikeep)
    O, I = a_o > THRESHOLD_VALUE, a_i > THRESHOLD_VALUE
    masks = dict(lost=O & ~I, noise=I & ~O, shared=O & I, sub=~O & ~I)
    if masks["lost"].sum() == 0 or masks["noise"].sum() == 0:   # same rule as the paper
        return None

    W_dec = sae.W_dec
    d_a = a_o - a_i
    parts = {k: (d_a * m.to(d_a.dtype)) @ W_dec for k, m in masks.items()}
    parts["err"] = e_o - e_i
    oracle = opre[okeep].mean(0) - ipre[ikeep].mean(0)
    total = sum(parts.values())
    on2 = oracle.dot(oracle).clamp(min=1e-12)

    info = dict(n_lost=int(masks["lost"].sum()), n_noise=int(masks["noise"].sum()),
                oracle_norm=oracle.norm().item(),
                recon_err=((total - oracle).norm() / oracle.norm().clamp(min=1e-12)).item())
    for k, v in parts.items():
        info[f"norm_{k}"] = v.norm().item()
        info[f"proj_{k}"] = (v.dot(oracle) / on2).item()

    paper_lost = (a_o * masks["lost"].to(a_o.dtype)) @ W_dec
    paper_noise = -(a_i * masks["noise"].to(a_i.dtype)) @ W_dec
    deltas = {"none": None, "oracle": oracle, "sae_all": oracle - parts["err"],
              "paper_both": paper_lost + paper_noise}
    for k in PARTS:
        deltas[f"only_{k}"] = parts[k]
        deltas[f"drop_{k}"] = oracle - parts[k]

    runs = {}
    for name, d in deltas.items():
        if d is None:
            lg, fin, ln = ilog, ifin, iln
        else:
            lg, _, fin, ln = run_model(model, itoks, hook, ikeep, delta=d)
        runs[name] = scores(ref, state(lg, fin, ln, ikeep))

    diff = (ref["final"] - state(ilog, ifin, iln, ikeep)["final"]) ** 2
    top = torch.topk(diff, 3)
    info["top3_share"] = (top.values.sum() / diff.sum().clamp(min=1e-12)).item()
    info["top3_dims"] = " ".join(str(i) for i in top.indices.tolist())
    return info, runs


def run(args):
    from sae_features import load_observer, load_sae, hook_for_layer
    layers = [int(x) for x in args.layers.split(",")]
    torch.manual_seed(args.seed)
    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    model = load_observer()
    records = []
    for layer in layers:
        sae, hook = load_sae(layer), hook_for_layer(layer)
        for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
            if args.perturbations and pert not in args.perturbations.split(","):
                continue
            g = g.sample(min(args.n, len(g)), random_state=args.seed)   # same sample as Exp. 5
            kept = 0
            for sid, r in g.iterrows():
                res = process_sentence(model, sae, hook, str(r["original"]), str(r["impossible"]))
                if res is None:
                    continue
                kept += 1
                info, runs = res
                for name, m in runs.items():
                    records.append(dict(dataset=ds, perturbation=pert, layer=layer,
                                        sentence_idx=sid, intervention=name, **m, **info))
            print(f"[L{layer}] {ds}/{pert}: {kept} sentences", flush=True)
        pd.DataFrame(records).to_csv(args.out, index=False)
        print(f"[layer {layer}] saved {len(records)} rows -> {args.out}", flush=True)


def summarize(args):
    df = pd.read_csv(args.out)
    keys = ["dataset", "perturbation", "layer"]
    idx = keys + ["sentence_idx"]
    pd.set_option("display.width", 250, "display.max_columns", 50)

    info_cols = ["recon_err", "oracle_norm", "top3_share"] + \
                [f"proj_{k}" for k in PARTS] + [f"norm_{k}" for k in PARTS]
    info = df[df.intervention == "none"][idx + info_cols]
    print("=== decomposition at the intervention layer (medians); proj_* sum to 1 ===")
    print(info.groupby(keys)[info_cols].median().round(3).to_string())

    wide = df.pivot_table(index=idx, columns="intervention", values=list(METRICS))
    order = ["oracle", "sae_all", "paper_both"] + [f"only_{k}" for k in PARTS] + \
            [f"drop_{k}" for k in PARTS]
    out = []
    for metric in METRICS:
        rest = pd.DataFrame({iv: 1 - wide[(metric, iv)] / wide[(metric, "none")] for iv in order})
        med = rest.groupby(level=keys).median()
        med.insert(0, "metric", metric)
        out.append(med.reset_index())
        print(f"\n=== median restoration, {metric} (0 = none, 1 = full repair) ===")
        print(med.drop(columns="metric").round(3).to_string())
    summ = pd.concat(out)
    summ.to_csv(Path(args.out).with_name("oracle_decomposition_summary.csv"), index=False,
                float_format="%.4f")

    # do the metrics agree on the paper's Lost-vs-Noise ordering?
    print("\n=== share of sentences where only_noise restores more than only_lost, per metric ===")
    rows = {}
    for metric in METRICS:
        r_l = 1 - wide[(metric, "only_lost")] / wide[(metric, "none")]
        r_n = 1 - wide[(metric, "only_noise")] / wide[(metric, "none")]
        rows[metric] = (r_n > r_l).groupby(level=keys).mean()
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,6,9")
    ap.add_argument("--n", type=int, default=200, help="sentences per (dataset, perturbation)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perturbations", default=None,
                    help="comma-separated subset of perturbations to run (default: all)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--summarize", action="store_true", help="only summarize --out")
    a = ap.parse_args()
    if not a.summarize:
        run(a)
    summarize(a)
