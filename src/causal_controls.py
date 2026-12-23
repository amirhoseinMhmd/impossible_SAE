"""Experiment 5 follow-up controls (answers to review comments on the steering experiment).

causal_patching.py shows that steering along the decoder directions of the LOST / NOISE
features moves the observer's state toward the Original. Four confounds remain, each
addressed here with the same sentences, layers and feature sets as before:

 1. Vector norms. "Remove Noise beats Re-add Lost" may only reflect ||d_noise|| > ||d_lost||.
    We record both norms, and add `noise_at_lost_norm` / `lost_at_noise_norm`: the same
    directions rescaled to the other vector's L2 norm.
 2. Proximity to the metric. Steering at layer 9 is closer to the final layer than at layer 3.
    Delta_state is measured at fixed offsets after the intervention site (resid_pre of block
    L+1 and L+2) as well as at the final residual stream (block 11 resid_post).
 3. Feature identity. `ctrl_perm_lost` / `ctrl_perm_noise` use the LOST / NOISE features (and
    their activations) of a DIFFERENT sentence from the same condition, count-matched. They
    have the right size, sparsity and "realistic feature" structure but the wrong identity;
    if the real intervention only beats random features because it approximates the oracle
    direction, a permuted donor should close part of that gap.
 4. Condition-level controls (leave-one-out over the other sentences of the same condition):
    `cond_dir` adds the mean per-sentence oracle direction of the other sentences (one vector
    per condition, no sentence-specific information), also rescaled to the norm of the
    sentence's own Lost+Noise vector (`cond_dir_at_both_norm`); `generic_noise` /
    `generic_lost` remove / add the features that are most often NOISE / LOST in the other
    sentences (count-matched, at their mean activations). If these match the sentence-specific
    vectors, the per-sentence Lost/Noise decomposition adds little.
 5. Controls kept from earlier: count-matched random features (`ctrl_lost`), mass-matched
    shared active features (`ctrl_noise_mass`), equal-norm random direction (`ctrl_dir_*`),
    and the per-sentence mean-shift `oracle`.

Restoration = 1 - gap(x) / gap(Perturbed), per measurement point; 0 no change, 1 full repair,
negative harm. Everything is computed against the clean Original run, alignment-free.

Usage (GPU recommended):
    python src/causal_controls.py --layers 3,6,9 --n 100 --k-ctrl 3
    python src/causal_controls.py --summarize
Layers must be <= 9 so that the +2 offset exists.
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

from sae_features import load_observer, load_sae, hook_for_layer, _build_keep_mask, device
from config import RESULTS_DIR, THRESHOLD_VALUE

FINAL_HOOK = "blocks.11.hook_resid_post"
DEFAULT_OUT = f"{RESULTS_DIR}/causal_controls.csv"
OFFSETS = (1, 2)


def meas_hooks(layer):
    return [f"blocks.{layer + k}.hook_resid_pre" for k in OFFSETS] + [FINAL_HOOK]


@torch.no_grad()
def run_model(model, tokens, hook, keep, delta, hooks):
    """One pass; optional steering delta (d_model,) at kept positions of `hook`.
    Returns final logits (seq, V), the (seq, d) residual at `hook`, and {hook: (seq, d)}."""
    store = {}

    def patch(act, hook):
        store["pre"] = act.detach().clone()
        if delta is not None:
            act = act.clone()
            act[0, keep] = act[0, keep] + delta
        return act

    def grab(name):
        def f(act, hook):
            store[name] = act.detach()
        return f

    logits = model.run_with_hooks(tokens, fwd_hooks=[(hook, patch)] + [(h, grab(h)) for h in hooks])
    return logits[0], store["pre"][0], {h: store[h][0] for h in hooks}


def summarize_state(logits, acts, keep, hooks):
    """Mean-pooled residual at each measurement hook and the position-averaged next-token
    distribution (log) over kept positions."""
    mp = [acts[h][keep].mean(0) for h in hooks]
    bag = torch.log(F.softmax(logits[keep], -1).mean(0) + 1e-12)
    return mp, bag


def distances(ref, cur):
    """gap_k1, gap_k2, gap_final and KL(O_bag || x_bag)."""
    mp_r, bag_r = ref
    mp_c, bag_c = cur
    gaps = [(a - b).norm().item() for a, b in zip(mp_r, mp_c)]
    kl = (bag_r.exp() * (bag_r - bag_c)).sum().item()
    return gaps + [kl]


def delta_from(W_dec, idx, mags):
    return (mags[:, None] * W_dec[idx]).sum(0)


def sample(rng, pool, k):
    if len(pool) == 0 or k == 0:
        return pool[:0]
    sel = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
    return pool[torch.as_tensor(sel, device=pool.device)]


def prepare(model, sae, hook, hooks, otext, itext):
    """Pass 1 for one sentence: clean and perturbed runs, feature sets, reference metrics."""
    otoks, itoks = model.to_tokens(otext), model.to_tokens(itext)
    okeep = _build_keep_mask(otoks[0].tolist()).to(device)
    ikeep = _build_keep_mask(itoks[0].tolist()).to(device)
    if okeep.sum() == 0 or ikeep.sum() == 0:
        return None
    ol, opre, oacts = run_model(model, otoks, hook, okeep, None, hooks)
    il, ipre, iacts = run_model(model, itoks, hook, ikeep, None, hooks)
    ofe = sae.encode(opre)[okeep].mean(0)
    ife = sae.encode(ipre)[ikeep].mean(0)
    O, I = ofe > THRESHOLD_VALUE, ife > THRESHOLD_VALUE
    lost, noise = torch.where(O & ~I)[0], torch.where(I & ~O)[0]
    if len(lost) == 0 or len(noise) == 0:
        return None
    ref = summarize_state(ol, oacts, okeep, hooks)
    noise_dense = torch.zeros_like(ife)
    noise_dense[noise] = ife[noise]
    lost_dense = torch.zeros_like(ofe)
    lost_dense[lost] = ofe[lost]
    return dict(noise_dense=noise_dense, lost_dense=lost_dense,itoks=itoks, ikeep=ikeep, O=O, I=I, ife=ife, lost=lost, noise=noise,
                a_lost=ofe[lost], b_noise=ife[noise], ref=ref,
                none=distances(ref, summarize_state(il, iacts, ikeep, hooks)),
                oracle=opre[okeep].mean(0) - ipre[ikeep].mean(0))


def donor_features(rng, donors, i, key, mkey, need):
    """Features (and activations) of another sentence, count-matched to `need` when possible."""
    order = [j for j in rng.permutation(len(donors)) if j != i and len(donors[j][key]) > 0]
    best = None
    for j in order[:10]:
        if len(donors[j][key]) >= need:
            best = j
            break
        if best is None or len(donors[j][key]) > len(donors[best][key]):
            best = j
    if best is None:
        return None, None
    idx, mags = donors[best][key], donors[best][mkey]
    if len(idx) > need:
        sel = torch.as_tensor(rng.choice(len(idx), size=need, replace=False), device=idx.device)
        idx, mags = idx[sel], mags[sel]
    return idx, mags


def interventions(model, sae, hook, hooks, W_dec, rng, k_ctrl, donors, i, group):
    d = donors[i]
    lost, noise, a_lost, b_noise = d["lost"], d["noise"], d["a_lost"], d["b_noise"]
    d_lost = delta_from(W_dec, lost, a_lost)
    d_noise = -delta_from(W_dec, noise, b_noise)
    d_both = d_lost + d_noise
    n_lost, n_noise = d_lost.norm(), d_noise.norm()
    both_on = torch.where(d["O"] & d["I"])[0]
    inactive = torch.where(~d["O"] & ~d["I"])[0]
    noise_mass = b_noise.sum()
    rows = {"none": (0, 0.0, d["none"])}

    def run_delta(delta):
        lg, _, acts = run_model(model, d["itoks"], hook, d["ikeep"], delta, hooks)
        return distances(d["ref"], summarize_state(lg, acts, d["ikeep"], hooks))

    def add(name, n, delta):
        rows[name] = (n, delta.norm().item(), run_delta(delta))

    def add_ctrl(name, n, fn):
        vals, norms = [], []
        for _ in range(k_ctrl):
            dl = fn()
            if dl is None:
                continue
            vals.append(run_delta(dl))
            norms.append(dl.norm().item())
        if vals:
            rows[name] = (n, float(np.mean(norms)), list(np.mean(vals, axis=0)))

    add("lost", len(lost), d_lost)
    add("noise", len(noise), d_noise)
    add("both", len(lost) + len(noise), d_both)
    add("oracle", 0, d["oracle"])
    # 1. equal-norm versions of the two vectors
    add("noise_at_lost_norm", len(noise), d_noise * (n_lost / n_noise.clamp(min=1e-8)))
    add("lost_at_noise_norm", len(lost), d_lost * (n_noise / n_lost.clamp(min=1e-8)))

    # random-feature controls kept from earlier
    def c_lost():
        idx = sample(rng, inactive, len(lost))
        mags = a_lost[torch.randperm(len(a_lost), device=a_lost.device)[:len(idx)]]
        return delta_from(W_dec, idx, mags)

    def c_noise_mass():
        perm = both_on[torch.randperm(len(both_on), device=both_on.device)]
        csum = torch.cumsum(d["ife"][perm], 0)
        idx = perm[: int((csum < noise_mass).sum().item()) + 1]
        return -delta_from(W_dec, idx, d["ife"][idx])

    # 3. permuted donors: right size and realistic features, wrong identity
    def c_perm_lost():
        idx, mags = donor_features(rng, donors, i, "lost", "a_lost", len(lost))
        return None if idx is None else delta_from(W_dec, idx, mags)

    def c_perm_noise():
        idx, mags = donor_features(rng, donors, i, "noise", "b_noise", len(noise))
        return None if idx is None else -delta_from(W_dec, idx, mags)

    def rand_dir(norm):
        v = torch.randn_like(d_both)
        return v / v.norm().clamp(min=1e-8) * norm

    add_ctrl("ctrl_lost", len(lost), c_lost)
    add_ctrl("ctrl_noise_mass", len(noise), c_noise_mass)
    add_ctrl("ctrl_perm_lost", len(lost), c_perm_lost)
    add_ctrl("ctrl_perm_noise", len(noise), c_perm_noise)
    for name, vec in (("lost", d_lost), ("noise", d_noise), ("both", d_both)):
        add_ctrl(f"ctrl_dir_{name}", 0, lambda n=vec.norm(): rand_dir(n))

    # 4. condition-level controls, leave-one-out
    if group["n"] > 1:
        v = (group["oracle"] - d["oracle"]) / (group["n"] - 1)
        add("cond_dir", 0, v)
        add("cond_dir_at_both_norm", 0, v * (d_both.norm() / v.norm().clamp(min=1e-8)))

        def generic(kind, k, sign):
            cnt = group[f"{kind}_cnt"] - (d[f"{kind}_dense"] > 0).float()
            tot = group[f"{kind}_sum"] - d[f"{kind}_dense"]
            mean = tot / cnt.clamp(min=1)
            idx = torch.topk(cnt + 1e-6 * mean, min(k, int((cnt > 0).sum().item()))).indices
            idx = idx[cnt[idx] > 0]
            return sign * delta_from(W_dec, idx, mean[idx]), len(idx)

        for kind, k, sign, name in (("noise", len(noise), -1.0, "generic_noise"),
                                    ("lost", len(lost), 1.0, "generic_lost")):
            vec, n_used = generic(kind, k, sign)
            add(name, n_used, vec)
    return rows


def run(args):
    layers = [int(x) for x in args.layers.split(",")]
    assert max(layers) + max(OFFSETS) <= 11, "layers must be <= 9 so the +2 offset exists"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    model = load_observer()
    records = []
    for layer in layers:
        sae, hook, hooks = load_sae(layer), hook_for_layer(layer), meas_hooks(layer)
        W_dec = sae.W_dec.detach()
        for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
            if args.perturbations and pert not in args.perturbations.split(","):
                continue
            g = g.sample(min(args.n, len(g)), random_state=args.seed)
            ids, donors = [], []
            for sid, r in g.iterrows():                       # pass 1
                p = prepare(model, sae, hook, hooks, str(r["original"]), str(r["impossible"]))
                if p is not None:
                    ids.append(sid)
                    donors.append(p)
            group = dict(n=len(donors),
                         noise_cnt=sum((x["noise_dense"] > 0).float() for x in donors),
                         noise_sum=sum(x["noise_dense"] for x in donors),
                         lost_cnt=sum((x["lost_dense"] > 0).float() for x in donors),
                         lost_sum=sum(x["lost_dense"] for x in donors),
                         oracle=sum(x["oracle"] for x in donors))
            for i, sid in enumerate(ids):                     # pass 2
                for name, (n, norm, m) in interventions(model, sae, hook, hooks, W_dec, rng,
                                                        args.k_ctrl, donors, i, group).items():
                    records.append(dict(dataset=ds, perturbation=pert, layer=layer, sentence_idx=sid,
                                        intervention=name, n_features=n, vec_norm=norm,
                                        gap_k1=m[0], gap_k2=m[1], gap_final=m[2], kl_bag=m[3]))
            print(f"[L{layer}] {ds}/{pert}: {len(ids)} sentences", flush=True)
        pd.DataFrame(records).to_csv(args.out, index=False)
        print(f"[layer {layer}] saved {len(records)} rows -> {args.out}", flush=True)


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    meds = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return tuple(np.percentile(meds, [2.5, 97.5]))


def summarize(args):
    df = pd.read_csv(args.out)
    idx = ["dataset", "perturbation", "layer", "sentence_idx"]
    wide = df.pivot_table(index=idx, columns="intervention", values=["gap_k1", "gap_k2", "gap_final", "kl_bag", "vec_norm"])
    wide = wide.dropna(subset=[("gap_final", "none")])

    def rest(sub, m, iv):
        return 1 - sub[(m, iv)] / sub[(m, "none")]

    def fmt(x):
        lo, hi = boot_ci(x)
        return f"{np.nanmedian(x):+.3f} [{lo:+.3f},{hi:+.3f}]"

    print("\n=== 1. VECTOR NORMS: median ||d_lost||, ||d_noise|| and their ratio, per layer ===")
    for key, sub in wide.groupby(level=["perturbation", "layer"]):
        nl, nn = sub[("vec_norm", "lost")], sub[("vec_norm", "noise")]
        print(f"{key[0]:15s} L{key[1]:<2d} |lost|={nl.median():7.2f} |noise|={nn.median():7.2f} "
              f"ratio noise/lost={np.median(nn / nl):5.2f}")

    print("\n=== 1b. EQUAL-NORM comparison, restoration of the final-layer state [95% CI] ===")
    print("    noise vs lost at their own norms, then both at the OTHER vector's norm")
    for key, sub in wide.groupby(level=["perturbation", "layer"]):
        print(f"{key[0]:15s} L{key[1]:<2d} lost {fmt(rest(sub,'gap_final','lost'))} | noise {fmt(rest(sub,'gap_final','noise'))}"
              f" || noise@lost-norm {fmt(rest(sub,'gap_final','noise_at_lost_norm'))}"
              f" | lost@noise-norm {fmt(rest(sub,'gap_final','lost_at_noise_norm'))}")

    for m, label in (("gap_k1", "+1 layer after the intervention site"), ("gap_k2", "+2 layers after the site"),
                     ("gap_final", "final residual stream (block 11 resid_post)"), ("kl_bag", "next-token KL (bag)")):
        print(f"\n=== 2/3. RESTORATION measured at {label}; win = fraction of sentences where real beats control ===")
        for key, sub in wide.groupby(level=["perturbation", "layer"]):
            line = f"{key[0]:15s} L{key[1]:<2d}"
            for iv, ctrls in (("lost", ["ctrl_lost", "ctrl_perm_lost", "ctrl_dir_lost"]),
                              ("noise", ["ctrl_noise_mass", "ctrl_perm_noise", "ctrl_dir_noise"])):
                line += f" | {iv} {np.nanmedian(rest(sub, m, iv)):+.3f}"
                for c in ctrls:
                    if (m, c) in sub.columns:
                        win = (sub[(m, c)] > sub[(m, iv)]).mean()
                        line += f" [{c.replace('ctrl_', '')} {np.nanmedian(rest(sub, m, c)):+.3f} win={win:.2f}]"
            line += f" | both {np.nanmedian(rest(sub, m, 'both')):+.3f}  oracle {np.nanmedian(rest(sub, m, 'oracle')):+.3f}"
            print(line)

    print("\n=== 3b. PERMUTED-DONOR share: restoration of the permuted control / restoration of the real intervention ===")
    print("    values near 1 would mean identity does not matter; near 0 that it does")
    for key, sub in wide.groupby(level=["perturbation", "layer"]):
        out = []
        for iv, c in (("lost", "ctrl_perm_lost"), ("noise", "ctrl_perm_noise")):
            r, rc = np.nanmedian(rest(sub, "gap_final", iv)), np.nanmedian(rest(sub, "gap_final", c))
            out.append(f"{iv}: {rc / r:+.2f}" if r else f"{iv}: n/a")
        print(f"{key[0]:15s} L{key[1]:<2d} " + "  ".join(out))


def summarize_condition_level(args):
    df = pd.read_csv(args.out)
    if "cond_dir" not in set(df["intervention"]):
        print("\n(no condition-level controls in this CSV)")
        return
    idx = ["dataset", "perturbation", "layer", "sentence_idx"]
    wide = df.pivot_table(index=idx, columns="intervention", values=["gap_final", "kl_bag"])
    wide = wide.dropna(subset=[("gap_final", "none")])
    rest = lambda sub, m, iv: np.nanmedian(1 - sub[(m, iv)] / sub[(m, "none")])
    for m, label in (("gap_final", "final-layer state"), ("kl_bag", "next-token KL")):
        print(f"\n=== 4. CONDITION-LEVEL CONTROLS, restoration of the {label}: real | generic (share of real) ===")
        print("    noise vs generic_noise, lost vs generic_lost, both vs cond_dir (own norm / both norm), oracle")
        for key, sub in wide.groupby(level=["perturbation", "layer"]):
            r = {iv: rest(sub, m, iv) for iv in ("noise", "generic_noise", "lost", "generic_lost", "both",
                                                 "cond_dir", "cond_dir_at_both_norm", "oracle")}
            sh = lambda a, b: f"{r[a] / r[b]:+.2f}" if r[b] else "n/a"
            print(f"{key[0]:15s} L{key[1]:<2d} noise {r['noise']:+.3f} | generic {r['generic_noise']:+.3f} ({sh('generic_noise','noise')})"
                  f"   lost {r['lost']:+.3f} | generic {r['generic_lost']:+.3f} ({sh('generic_lost','lost')})"
                  f"   both {r['both']:+.3f} | cond_dir {r['cond_dir']:+.3f} ({sh('cond_dir','both')}),"
                  f" at both-norm {r['cond_dir_at_both_norm']:+.3f} ({sh('cond_dir_at_both_norm','both')})   oracle {r['oracle']:+.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,6,9")
    ap.add_argument("--n", type=int, default=100, help="sentences per (dataset, perturbation)")
    ap.add_argument("--k-ctrl", type=int, default=3, help="random control draws per sentence")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perturbations", default=None,
                    help="comma-separated subset of perturbations to run (default: all)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if not a.summarize:
        run(a)
    summarize(a)
    summarize_condition_level(a)
