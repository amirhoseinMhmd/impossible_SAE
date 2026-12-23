"""Experiment 5 (causal, v2): are the LOST / NOISE SAE features causally responsible
for the observer's representational damage?

v1 steered with one magnitude-matched random control and read KL at the final
token only; effects were ~1-2% and indistinguishable from control. v2 fixes the
design:

Sufficiency / repair (run on the PERTURBED text, layer L, markers untouched):
  lost    add  +sum_{f in LOST} a_O[f] W_dec[f]       (re-activate lost features)
  noise   add  -sum_{f in NOISE} a_I[f] W_dec[f]      (remove perturbation-induced features)
  both    lost + noise                                 (full feature-set repair)
  oracle  add  mean_O(resid) - mean_I(resid)           (ceiling for ANY sentence-level steering)
  ctrl_*  K random draws, size- and magnitude-matched:
            ctrl_lost  : random features inactive in both O and I, same magnitudes
            ctrl_noise : random features active in both O and I (stricter than removing
                         nothing: removing real active features always costs something)

Extra controls (v2.1):
  ctrl_noise_mass  remove a random subset of the features active in BOTH O and I whose
                   summed activation matches the NOISE set's (mass- not count-matched)
  ctrl_dir_*       random Gaussian direction in d_model with the SAME L2 norm as the
                   lost / noise / both delta (rules out "any vector of this size helps")
Dose-response (alpha sweep): lost / noise / both are re-run with the delta scaled by each
  alpha in --alphas (names `both_a0.5`, ...), with a norm-matched random direction
  `ctrl_dir_both_a<alpha>` at every alpha. A real mechanism should rise with alpha above
  the random-direction curve; a generic norm effect should not separate from it.
  `oracle` is a sentence-mean shift, a reference point and not a true ceiling.

Necessity (run on the ORIGINAL text, token-aligned, layer L):
  ablate_lost  subtract the LOST features' per-token contributions
  ablate_ctrl  subtract a mass-matched random subset of O & I (features that survive)
  If lost features matter more than surviving ones, ablate_lost >> ablate_ctrl.

All metrics compare to the clean Original run and are alignment-free
(perturbation scrambles token order, so per-position metrics are invalid):
  gap_rep  ||meanpool(final resid) - meanpool_O(final resid)||   (downstream state)
  kl_bag   KL(mean next-token distribution of O || that of x)    (all positions)
  kl_last  KL at the final position
  kl_pos   mean per-position KL (only valid for token-aligned necessity runs)
Restoration of an intervention is 1 - metric(x)/metric(perturbed): 0 = nothing,
1 = full repair, <0 = harm. Normalise by `oracle` to get the share of
achievable repair explained by SAE features.

Usage:
    python src/causal_patching.py --layers 3,6,9 --n 200 --k-ctrl 5 --alphas 0.25,0.5,2,4
    python src/causal_patching.py --summarize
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
DEFAULT_OUT = f"{RESULTS_DIR}/causal_patching_v21.csv"


@torch.no_grad()
def forward(model, tokens, hook, keep, delta=None, token_delta=None):
    """One pass. Optionally add `delta` (d_model,) at kept positions of `hook`,
    or subtract `token_delta` (seq, d_model). Returns logits, hook resid, final resid."""
    store = {}

    def patch(act, hook):
        store["pre"] = act.detach().clone()
        if delta is not None:
            act = act.clone()
            act[0, keep] = act[0, keep] + delta
        if token_delta is not None:
            act = act - token_delta[None]
        return act

    def grab_final(act, hook):
        store["final"] = act.detach()

    logits = model.run_with_hooks(tokens, fwd_hooks=[(hook, patch), (FINAL_HOOK, grab_final)])
    return logits[0], store["pre"], store["final"][0]


def kl(p_logp, q_logp):
    """KL(p || q) from log-probs."""
    return (p_logp.exp() * (p_logp - q_logp)).sum(-1)


def summarize_run(ref, logits, final, keep):
    """Alignment-free metrics of a run vs the clean reference (dict from `reference`)."""
    mp = final[keep].mean(0)
    bag = torch.log(F.softmax(logits[keep], -1).mean(0) + 1e-12)
    last = F.log_softmax(logits[-1], -1)
    out = dict(gap_rep=(mp - ref["mp"]).norm().item(),
               kl_bag=kl(ref["bag"], bag).item(),
               kl_last=kl(ref["last"], last).item(),
               kl_pos=np.nan)
    if ref["n"] == logits.shape[0] and torch.equal(ref["keep"], keep):  # token-aligned
        lp = F.log_softmax(logits[keep], -1)
        out["kl_pos"] = kl(ref["lp"], lp).mean().item()
    return out


def reference(logits, final, keep):
    return dict(mp=final[keep].mean(0),
                bag=torch.log(F.softmax(logits[keep], -1).mean(0) + 1e-12),
                last=F.log_softmax(logits[-1], -1),
                lp=F.log_softmax(logits[keep], -1),
                n=logits.shape[0], keep=keep)


def delta_from(W_dec, idx, mags):
    return (mags[:, None] * W_dec[idx]).sum(0)


def sample(rng, pool, k):
    if len(pool) == 0 or k == 0:
        return pool[:0]
    sel = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
    return pool[torch.as_tensor(sel, device=pool.device)]


def process_sentence(observer, sae, hook, W_dec, rng, k_ctrl, alphas, otext, itext):
    otoks, itoks = observer.to_tokens(otext), observer.to_tokens(itext)
    okeep = _build_keep_mask(otoks[0].tolist()).to(device)
    ikeep = _build_keep_mask(itoks[0].tolist()).to(device)
    if okeep.sum() == 0 or ikeep.sum() == 0:
        return None

    ologits, opre, ofinal = forward(observer, otoks, hook, okeep)
    ilogits, ipre, ifinal = forward(observer, itoks, hook, ikeep)
    ref = reference(ologits, ofinal, okeep)

    ofeat_tok = sae.encode(opre)[0]                       # (seq, d_sae) token-level
    ofeats = ofeat_tok[okeep].mean(0)
    ifeats = sae.encode(ipre)[0][ikeep].mean(0)
    O, I = ofeats > THRESHOLD_VALUE, ifeats > THRESHOLD_VALUE
    lost = torch.where(O & ~I)[0]
    noise = torch.where(I & ~O)[0]
    both_on = torch.where(O & I)[0]
    if len(lost) == 0 or len(noise) == 0:
        return None
    inactive = torch.where(~O & ~I)[0]
    a_lost, b_noise = ofeats[lost], ifeats[noise]

    rows = {}  # intervention -> (n_features, metrics)

    def run_i(name, n, delta):
        lg, _, fin = forward(observer, itoks, hook, ikeep, delta=delta)
        rows[name] = (n, summarize_run(ref, lg, fin, ikeep))

    rows["none"] = (0, summarize_run(ref, ilogits, ifinal, ikeep))
    d_lost = delta_from(W_dec, lost, a_lost)
    d_noise = -delta_from(W_dec, noise, b_noise)
    run_i("lost", len(lost), d_lost)
    run_i("noise", len(noise), d_noise)
    run_i("both", len(lost) + len(noise), d_lost + d_noise)
    run_i("oracle", 0, opre[0][okeep].mean(0) - ipre[0][ikeep].mean(0))

    d_both = d_lost + d_noise
    noise_mass = b_noise.sum()

    def rand_dir(norm):
        v = torch.randn_like(d_both)
        return v / v.norm().clamp(min=1e-8) * norm

    def mean_metrics(lst):
        return {m: float(np.mean([d[m] for d in lst])) for m in lst[0]}  # kl_pos stays NaN

    def run_ctrl(delta_fn):
        out = []
        for _ in range(k_ctrl):
            lg, _, fin = forward(observer, itoks, hook, ikeep, delta=delta_fn())
            out.append(summarize_run(ref, lg, fin, ikeep))
        return mean_metrics(out)

    # count-matched controls (v2): random inactive features / random shared active features
    def ctrl_lost_delta():
        idx = sample(rng, inactive, len(lost))
        mags = a_lost[torch.randperm(len(a_lost), device=a_lost.device)[:len(idx)]]
        return delta_from(W_dec, idx, mags)

    def ctrl_noise_delta():
        idx = sample(rng, both_on, len(noise))
        return -delta_from(W_dec, idx, ifeats[idx])

    # mass-matched control: random shared active features until summed activation >= noise mass
    def ctrl_noise_mass_delta():
        perm = both_on[torch.randperm(len(both_on), device=both_on.device)]
        csum = torch.cumsum(ifeats[perm], 0)
        idx = perm[: int((csum < noise_mass).sum().item()) + 1]
        return -delta_from(W_dec, idx, ifeats[idx])

    rows["ctrl_lost"] = (len(lost), run_ctrl(ctrl_lost_delta))
    rows["ctrl_noise"] = (len(noise), run_ctrl(ctrl_noise_delta))
    rows["ctrl_noise_mass"] = (len(noise), run_ctrl(ctrl_noise_mass_delta))

    # norm-matched random directions
    for name, d in (("lost", d_lost), ("noise", d_noise), ("both", d_both)):
        nrm = d.norm()
        rows[f"ctrl_dir_{name}"] = (0, run_ctrl(lambda nrm=nrm: rand_dir(nrm)))

    # alpha sweep (dose-response) with norm-matched random direction for `both`
    for a in alphas:
        tag = f"a{a:g}"
        run_i(f"lost_{tag}", len(lost), a * d_lost)
        run_i(f"noise_{tag}", len(noise), a * d_noise)
        run_i(f"both_{tag}", len(lost) + len(noise), a * d_both)
        nrm = a * d_both.norm()
        rows[f"ctrl_dir_both_{tag}"] = (0, run_ctrl(lambda nrm=nrm: rand_dir(nrm)))

    # necessity on the Original text (token-aligned, so kl_pos is valid)
    def ablate(name, idx):
        contrib = ofeat_tok[:, idx] @ W_dec[idx] if len(idx) else torch.zeros_like(opre[0])
        lg, _, fin = forward(observer, otoks, hook, okeep, token_delta=contrib)
        rows[name] = (len(idx), summarize_run(ref, lg, fin, okeep))

    ablate("ablate_lost", lost)
    mass = a_lost.sum()
    perm = both_on[torch.randperm(len(both_on), device=both_on.device)]
    csum = torch.cumsum(ofeats[perm], 0)
    ctrl_idx = perm[: int((csum < mass).sum().item()) + 1]  # mass-matched prefix
    ablate("ablate_ctrl", ctrl_idx)
    return rows


def run(args):
    layers = [int(x) for x in args.layers.split(",")]
    alphas = [float(x) for x in args.alphas.split(",") if x]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    observer = load_observer()
    records = []
    for layer in layers:
        sae, hook = load_sae(layer), hook_for_layer(layer)
        W_dec = sae.W_dec.detach()
        for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
            if args.perturbations and pert not in args.perturbations.split(","):
                continue
            g = g.sample(min(args.n, len(g)), random_state=args.seed)
            for sid, r in g.iterrows():
                res = process_sentence(observer, sae, hook, W_dec, rng, args.k_ctrl, alphas,
                                       str(r["original"]), str(r["impossible"]))
                if res is None:
                    continue
                for name, (n, m) in res.items():
                    records.append(dict(dataset=ds, perturbation=pert, layer=layer,
                                        sentence_idx=sid, intervention=name,
                                        n_features=n, bleu_rec=r["bleu_rec"], **m))
            print(f"[L{layer}] {ds}/{pert} done", flush=True)
        pd.DataFrame(records).to_csv(args.out, index=False)
        print(f"[layer {layer}] saved {len(records)} rows -> {args.out}", flush=True)


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    meds = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return np.percentile(meds, [2.5, 97.5])


def summarize(args):
    from scipy import stats
    df = pd.read_csv(args.out)
    wide = df.pivot_table(index=["dataset", "perturbation", "layer", "sentence_idx"],
                          columns="intervention", values=["gap_rep", "kl_bag", "kl_last", "kl_pos"])
    wide = wide.dropna(subset=[("gap_rep", "none")])
    bleu = df.groupby(["dataset", "perturbation", "layer", "sentence_idx"])["bleu_rec"].first()

    def rest(metric, iv):
        return 1 - wide[(metric, iv)] / wide[(metric, "none")]

    for metric in ("gap_rep", "kl_bag", "kl_last"):
        out = []
        for key, idx in wide.groupby(level=["perturbation", "layer"]).groups.items():
            sub = wide.loc[idx]
            row = dict(perturbation=key[0], layer=key[1], n=len(sub))
            for iv in ("lost", "ctrl_lost", "noise", "ctrl_noise", "both", "oracle"):
                row[iv] = (1 - sub[(metric, iv)] / sub[(metric, "none")]).median()
            for iv, c in (("lost", "ctrl_lost"), ("noise", "ctrl_noise")):
                diff = sub[(metric, c)] - sub[(metric, iv)]   # >0 -> real beats control
                row[f"{iv}_win"] = (diff > 0).mean()
                row[f"{iv}_p"] = stats.wilcoxon(diff).pvalue if diff.abs().sum() > 0 else np.nan
            row["share_of_oracle"] = row["both"] / row["oracle"] if row["oracle"] else np.nan
            out.append(row)
        print(f"\n=== repair on perturbed text: median restoration ({metric}); "
              f"*_win = frac sentences where real > control ===")
        print(pd.DataFrame(out).round(3).to_string(index=False))

    print("\n=== necessity on Original: kl_pos (ablate_lost vs mass-matched ablate_ctrl) ===")
    nec = wide[[("kl_pos", "ablate_lost"), ("kl_pos", "ablate_ctrl")]].dropna()
    for key, sub in nec.groupby(level=["perturbation", "layer"]):
        ratio = np.log(sub[("kl_pos", "ablate_lost")] / sub[("kl_pos", "ablate_ctrl")].clip(lower=1e-9))
        lo, hi = boot_ci(ratio)
        print(f"{key[0]:15s} L{key[1]:<2d} n={len(sub):4d} median log(lost/ctrl)={ratio.median():+.3f} "
              f"[{lo:+.3f},{hi:+.3f}]  frac lost>ctrl={(ratio > 0).mean():.2f}")

    print("\n=== link to text-level recovery: Spearman(restoration[both], BLEU), per perturbation ===")
    r = rest("gap_rep", "both").rename("r").to_frame().join(bleu)
    for p, sub in r.groupby(level="perturbation"):
        rho, pv = stats.spearmanr(sub["r"], sub["bleu_rec"], nan_policy="omit")
        print(f"{p:15s} rho={rho:+.3f} p={pv:.1e}")


def summarize_controls(args):
    """v2.1 tables: stricter controls, effect sizes with CIs, dose-response."""
    from scipy import stats
    df = pd.read_csv(args.out)
    ivs = set(df["intervention"])
    if "ctrl_dir_both" not in ivs:
        print("\n(no v2.1 interventions in this CSV; rerun without --summarize)")
        return
    wide = df.pivot_table(index=["dataset", "perturbation", "layer", "sentence_idx"],
                          columns="intervention", values=["gap_rep", "kl_bag"])
    wide = wide.dropna(subset=[("gap_rep", "none")])

    def rest(sub, metric, iv):
        return 1 - sub[(metric, iv)] / sub[(metric, "none")]

    def fmt(x):
        lo, hi = boot_ci(x.dropna())
        return f"{x.median():+.3f} [{lo:+.3f},{hi:+.3f}]"

    pairs = [("lost", ["ctrl_lost", "ctrl_dir_lost"]),
             ("noise", ["ctrl_noise", "ctrl_noise_mass", "ctrl_dir_noise"]),
             ("both", ["ctrl_dir_both"])]
    for metric in ("gap_rep", "kl_bag"):
        print(f"\n=== v2.1 controls, {metric}: median restoration [95% bootstrap CI]; "
              f"win = frac sentences where real beats control ===")
        for key, sub in wide.groupby(level=["perturbation", "layer"]):
            line = f"{key[0]:15s} L{key[1]:<2d} n={len(sub):4d}"
            for iv, ctrls in pairs:
                line += f" | {iv} {fmt(rest(sub, metric, iv))}"
                for c in ctrls:
                    win = (sub[(metric, c)] > sub[(metric, iv)]).mean()
                    line += f"  vs {c}: {fmt(rest(sub, metric, c))} win={win:.2f}"
            print(line)
        # versus zero (removing noise should help, not merely hurt less than a control)
        print(f"--- {metric}: one-sided Wilcoxon, restoration > 0 (noise / both) ---")
        for key, sub in wide.groupby(level=["perturbation", "layer"]):
            ps = [stats.wilcoxon(rest(sub, metric, iv).dropna(), alternative="greater").pvalue
                  for iv in ("noise", "both")]
            print(f"{key[0]:15s} L{key[1]:<2d} p(noise>0)={ps[0]:.1e} p(both>0)={ps[1]:.1e}")

    alphas = sorted({float(i.split("_a")[1]) for i in ivs if i.startswith("both_a")} | {1.0})
    for metric in ("gap_rep", "kl_bag"):
        print(f"\n=== dose-response, {metric}: median restoration of `both` (real / random dir) "
              f"at alpha = {alphas} ===")
        for key, sub in wide.groupby(level=["perturbation", "layer"]):
            cells = []
            for a in alphas:
                real, ctrl = ("both", "ctrl_dir_both") if a == 1.0 else (
                    f"both_a{a:g}", f"ctrl_dir_both_a{a:g}")
                cells.append(f"{rest(sub, metric, real).median():+.2f}/"
                             f"{rest(sub, metric, ctrl).median():+.2f}")
            print(f"{key[0]:15s} L{key[1]:<2d} " + "  ".join(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,6,9")
    ap.add_argument("--n", type=int, default=200, help="sentences per (dataset, perturbation)")
    ap.add_argument("--k-ctrl", type=int, default=5, help="random control draws per sentence")
    ap.add_argument("--alphas", default="0.25,0.5,2,4",
                    help="delta scales for the dose-response sweep (1 is the main run); '' to skip")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perturbations", default=None,
                    help="comma-separated subset of perturbations to run (default: all)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--summarize", action="store_true", help="only print stats from --out")
    a = ap.parse_args()
    if not a.summarize:
        run(a)
    summarize(a)
    summarize_controls(a)
