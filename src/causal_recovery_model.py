"""Experiment 7 (causal, on the RECOVERY model): do the Noise / Lost SAE features
causally drive the fine-tuned recovery model's failures?

causal_patching.py intervenes on a frozen base-GPT-2 observer. This script moves the
same interventions into the fine-tuned recovery model itself, and measures what the
model is for: producing the Original sentence.

Setup per sentence (recovery model M for the (dataset, perturbation) pair, layer L):
  prompt(x) = "Fix this text: {x}\\nCorrected:"
  O, I      = active-feature sets (mean-pooled over the sentence span of the prompt, markers
              masked, threshold 0.01) of M reading prompt(original) / prompt(perturbed)
  LOST = O \\ I, NOISE = I \\ O, with the same magnitudes as causal_patching.py.

Repair (run on prompt(perturbed); delta added to resid_pre of block L at the sentence-span
positions only, during prefill; decoding then continues from the patched KV cache):
  lost / noise / both / oracle, alpha sweep, and the v2.1 controls
  (ctrl_lost, ctrl_noise_mass, ctrl_dir_*).
Damage (run on prompt(original)):
  inject_noise     add +sum_{f in NOISE} b_I[f] W_dec[f]   (does importing the noise break M?)
  ctrl_inject      same count, random features inactive in O, same magnitudes
  ctrl_dir_inject  norm-matched random direction
Reference:
  clean            prompt(original), no intervention  (the achievable floor)

Metrics: teacher-forced NLL (per token) of " {original}<eos>" given the prompt, and, for a
subset of interventions, greedy-decoded BLEU / exact match against the Original.
Headroom = nll[none] - nll[clean]. Repair is only measurable where headroom > 0, so the
summary reports all sentences AND the high-headroom ones (where M actually struggles).

SAE note: the jb SAEs were trained on TransformerLens residuals, which have the d_model mean
removed from every write (center_writing_weights). HF hidden states are not centred, so the
residual is centred before every SAE.encode here. `--selfcheck` verifies this against
TransformerLens on base GPT-2 and reports SAE explained variance on the fine-tuned model.

Usage:
    python src/causal_recovery_model.py --selfcheck
    python src/causal_recovery_model.py --layers 3,6,9 --n 200 --k-ctrl 3
    python src/causal_recovery_model.py --summarize [--out a.csv,b.csv,c.csv]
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

from config import RESULTS_DIR, THRESHOLD_VALUE, DATASETS, PERTURBATIONS, recovery_model
from utils.utils import MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR

device = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_OUT = f"{RESULTS_DIR}/causal_recovery_model.csv"
PREFIX, SUFFIX = "Fix this text:", "\nCorrected:"
MARKERS = (MARKER_REV, MARKER_HOP_SING, MARKER_HOP_PLUR)

# interventions whose greedy decode is scored (single control draw each)
DECODE = {"none", "clean", "lost", "noise", "both", "oracle", "ctrl_noise_mass", "ctrl_dir_both"}


# ----------------------------------------------------------------------------- model utils
def load_recovery(ds, pert):
    from recovery import load_translation_model  # lazy: pulls in HF only when needed
    return load_translation_model(recovery_model(ds, pert))


def load_sae(layer):
    from sae_lens import SAE
    from config import SAE_RELEASE
    res = SAE.from_pretrained(release=SAE_RELEASE, sae_id=f"blocks.{layer}.hook_resid_pre")
    return (res[0] if isinstance(res, tuple) else res).to(device).eval()


def center(x):
    """Match TransformerLens' centred residual stream."""
    return x - x.mean(-1, keepdim=True)


class Patcher:
    """Pre-hook on block L: records resid_pre and optionally adds a delta at `pos`."""

    def __init__(self, model, layer):
        self.state = dict(delta=None, pos=None, store=None)
        self.handle = model.transformer.h[layer].register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        hs = args[0] if args else kwargs["hidden_states"]
        st = self.state
        if st["store"] is not None:
            st["store"]["resid"] = hs.detach()
        if st["delta"] is not None and hs.shape[1] > int(st["pos"].max()):  # prefill only
            hs = hs.clone()
            hs[0, st["pos"]] = hs[0, st["pos"]] + st["delta"].to(hs.dtype)
            if args:
                args = (hs,) + tuple(args[1:])
            else:
                kwargs = dict(kwargs, hidden_states=hs)
        return args, kwargs

    def set(self, delta=None, pos=None, store=None):
        self.state.update(delta=delta, pos=pos, store=store)

    def remove(self):
        self.handle.remove()


def build_prompt(tok, text):
    """Token ids of the prompt plus the (start, end) span of the sentence tokens."""
    pre = tok.encode(PREFIX, add_special_tokens=False)
    suf = tok.encode(SUFFIX, add_special_tokens=False)
    ids = tok.encode(f"{PREFIX} {text}{SUFFIX}", add_special_tokens=False)
    if ids[:len(pre)] != pre or ids[len(ids) - len(suf):] != suf or len(ids) <= len(pre) + len(suf):
        return None
    return ids, len(pre), len(ids) - len(suf)


def marker_ids(tok):
    out = set()
    for m in MARKERS:
        out.update(tok.encode(m, add_special_tokens=False))
        if m in tok.get_added_vocab():
            out.add(tok.get_added_vocab()[m])
    return out


@torch.no_grad()
def run_prompt(model, patcher, ids, delta=None, pos=None, want_resid=False):
    """Prefill with optional patch. Returns (logits (seq, V), resid_pre (seq, d) or None, pkv)."""
    store = {} if want_resid else None
    patcher.set(delta=delta, pos=pos, store=store)
    out = model(torch.tensor([ids], device=device), use_cache=True)
    patcher.set()
    return out.logits[0], (store["resid"][0] if want_resid else None), out.past_key_values


def target_nll(logits, ids, target):
    """Mean per-token NLL of `target` ids continuing the prompt, teacher-forced.
    `logits` are prefill logits (last row predicts target[0]); for the rest we need a second
    pass, so this takes full logits over prompt+target."""
    n = len(ids)
    lp = F.log_softmax(logits[n - 1: n - 1 + len(target)], -1)
    return -lp[torch.arange(len(target)), torch.tensor(target, device=lp.device)].mean().item()


@torch.no_grad()
def nll_with_patch(model, patcher, ids, target, delta=None, pos=None):
    patcher.set(delta=delta, pos=pos)
    out = model(torch.tensor([ids + target], device=device))
    patcher.set()
    return target_nll(out.logits[0], ids, target)


@torch.no_grad()
def greedy_decode(model, patcher, tok, ids, delta, pos, max_new):
    """Prefill with the patch, then decode greedily from the patched KV cache (hook off)."""
    logits, _, pkv = run_prompt(model, patcher, ids, delta=delta, pos=pos)
    out = []
    nxt = int(logits[-1].argmax())
    for _ in range(max_new):
        if nxt == tok.eos_token_id:
            break
        out.append(nxt)
        o = model(torch.tensor([[nxt]], device=device), past_key_values=pkv, use_cache=True)
        pkv = o.past_key_values
        nxt = int(o.logits[0, -1].argmax())
    return tok.decode(out, skip_special_tokens=True).strip()


def bleu_em(ref, hyp):
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    b = sentence_bleu([ref.split()], hyp.split(), smoothing_function=SmoothingFunction().method1) \
        if hyp.strip() else 0.0
    return b, float(ref.strip() == hyp.strip())


# ----------------------------------------------------------------------------- features
def span_features(sae, resid, span, keep):
    """Mean-pooled SAE activations over kept span positions. resid: (seq, d)."""
    s, e = span
    feats = sae.encode(center(resid[s:e]))
    return feats[keep].mean(0)


def explained_variance(sae, resid, span):
    x = center(resid[span[0]:span[1]])
    rec = sae.decode(sae.encode(x))
    return 1 - ((x - rec) ** 2).sum().item() / ((x - x.mean(0)) ** 2).sum().item()


def delta_from(W_dec, idx, mags):
    return (mags[:, None] * W_dec[idx]).sum(0)


def sample(rng, pool, k):
    if len(pool) == 0 or k == 0:
        return pool[:0]
    sel = rng.choice(len(pool), size=min(k, len(pool)), replace=False)
    return pool[torch.as_tensor(sel, device=pool.device)]


# ----------------------------------------------------------------------------- one sentence
def process_sentence(model, tok, patcher, sae, W_dec, rng, k_ctrl, alphas, otext, itext, max_tokens):
    po, pi = build_prompt(tok, otext), build_prompt(tok, itext)
    if po is None or pi is None:
        return None
    oids, os_, oe = po
    iids, is_, ie = pi
    if max(len(oids), len(iids)) > max_tokens:
        return None
    mk = marker_ids(tok)
    okeep = torch.tensor([t not in mk for t in oids[os_:oe]], device=device)
    ikeep = torch.tensor([t not in mk for t in iids[is_:ie]], device=device)
    if okeep.sum() == 0 or ikeep.sum() == 0:
        return None
    target = tok.encode(" " + otext.strip(), add_special_tokens=False) + [tok.eos_token_id]
    ipos = torch.arange(is_, ie, device=device)[ikeep]   # patched positions (markers untouched)
    opos = torch.arange(os_, oe, device=device)[okeep]

    _, oresid, _ = run_prompt(model, patcher, oids, want_resid=True)
    _, iresid, _ = run_prompt(model, patcher, iids, want_resid=True)
    ofeats = span_features(sae, oresid, (os_, oe), okeep)
    ifeats = span_features(sae, iresid, (is_, ie), ikeep)
    O, I = ofeats > THRESHOLD_VALUE, ifeats > THRESHOLD_VALUE
    lost, noise = torch.where(O & ~I)[0], torch.where(I & ~O)[0]
    both_on, inactive = torch.where(O & I)[0], torch.where(~O & ~I)[0]
    if len(lost) == 0 or len(noise) == 0:
        return None
    a_lost, b_noise = ofeats[lost], ifeats[noise]
    d_lost = delta_from(W_dec, lost, a_lost)
    d_noise = -delta_from(W_dec, noise, b_noise)
    d_both = d_lost + d_noise
    noise_mass = b_noise.sum()
    d_oracle = center(oresid[opos]).mean(0) - center(iresid[ipos]).mean(0)

    rows = {}

    def nll_i(delta):   # perturbed prompt, patched
        return nll_with_patch(model, patcher, iids, target, delta=delta, pos=ipos)

    def dec(delta):
        text = greedy_decode(model, patcher, tok, iids, delta, ipos if delta is not None else None,
                             max_new=len(target) + 10)
        return bleu_em(otext.strip(), text)

    def add(name, n, delta, decode=False):
        b, e = dec(delta) if (decode and name in DECODE) else (np.nan, np.nan)
        rows[name] = dict(n_features=n, nll=nll_i(delta), bleu_dec=b, em_dec=e)

    def add_ctrl(name, n, fn):
        vals = [nll_i(fn()) for _ in range(k_ctrl)]
        b, e = dec(fn()) if name in DECODE else (np.nan, np.nan)
        rows[name] = dict(n_features=n, nll=float(np.mean(vals)), bleu_dec=b, em_dec=e)

    def rand_dir(norm):
        v = torch.randn_like(d_both)
        return v / v.norm().clamp(min=1e-8) * norm

    add("none", 0, None, decode=True)
    rows["none"]["sae_ev"] = explained_variance(sae, iresid, (is_, ie))
    rows["none"]["n_tok"] = len(iids)
    # clean reference: the original prompt
    nb, eb = bleu_em(otext.strip(), greedy_decode(model, patcher, tok, oids, None, None, len(target) + 10))
    rows["clean"] = dict(n_features=0, bleu_dec=nb, em_dec=eb,
                         nll=nll_with_patch(model, patcher, oids, target))

    add("lost", len(lost), d_lost, True)
    add("noise", len(noise), d_noise, True)
    add("both", len(lost) + len(noise), d_both, True)
    add("oracle", 0, d_oracle, True)
    for a in alphas:
        add(f"lost_a{a:g}", len(lost), a * d_lost)
        add(f"noise_a{a:g}", len(noise), a * d_noise)
        add(f"both_a{a:g}", len(lost) + len(noise), a * d_both)

    def c_lost():
        idx = sample(rng, inactive, len(lost))
        mags = a_lost[torch.randperm(len(a_lost), device=a_lost.device)[:len(idx)]]
        return delta_from(W_dec, idx, mags)

    def c_noise_mass():
        perm = both_on[torch.randperm(len(both_on), device=both_on.device)]
        csum = torch.cumsum(ifeats[perm], 0)
        idx = perm[: int((csum < noise_mass).sum().item()) + 1]
        return -delta_from(W_dec, idx, ifeats[idx])

    add_ctrl("ctrl_lost", len(lost), c_lost)
    add_ctrl("ctrl_noise_mass", len(noise), c_noise_mass)
    for name, d in (("lost", d_lost), ("noise", d_noise), ("both", d_both)):
        add_ctrl(f"ctrl_dir_{name}", 0, lambda n=d.norm(): rand_dir(n))
    for a in alphas:
        add_ctrl(f"ctrl_dir_both_a{a:g}", 0, lambda n=a * d_both.norm(): rand_dir(n))

    # damage: inject the Noise features into the ORIGINAL prompt
    d_inj = delta_from(W_dec, noise, b_noise)
    inactive_o = torch.where(~O)[0]

    def nll_o(delta):
        return nll_with_patch(model, patcher, oids, target, delta=delta, pos=opos)

    def c_inject():
        idx = sample(rng, inactive_o, len(noise))
        return delta_from(W_dec, idx, b_noise[torch.randperm(len(b_noise), device=b_noise.device)][:len(idx)])

    rows["inject_noise"] = dict(n_features=len(noise), nll=nll_o(d_inj), bleu_dec=np.nan, em_dec=np.nan)
    rows["ctrl_inject"] = dict(n_features=len(noise), nll=float(np.mean([nll_o(c_inject()) for _ in range(k_ctrl)])),
                               bleu_dec=np.nan, em_dec=np.nan)
    rows["ctrl_dir_inject"] = dict(n_features=0, nll=float(np.mean([nll_o(rand_dir(d_inj.norm())) for _ in range(k_ctrl)])),
                                   bleu_dec=np.nan, em_dec=np.nan)
    return rows


# ----------------------------------------------------------------------------- driver
def run(args):
    layers = [int(x) for x in args.layers.split(",")]
    alphas = [float(x) for x in args.alphas.split(",") if x]
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    saes = {L: load_sae(L) for L in layers}
    records = []
    for (ds, pert), g in surface.groupby(["dataset", "perturbation"]):
        if args.perturbations and pert not in args.perturbations.split(","):
            continue
        if args.datasets and ds not in args.datasets.split(","):
            continue
        tok, model = load_recovery(ds, pert)
        g = g.sample(min(args.n, len(g)), random_state=args.seed)
        for L in layers:
            patcher, sae = Patcher(model, L), saes[L]
            W_dec = sae.W_dec.detach()
            for sid, r in g.iterrows():
                res = process_sentence(model, tok, patcher, sae, W_dec, rng, args.k_ctrl, alphas,
                                       str(r["original"]), str(r["impossible"]), args.max_tokens)
                if res is None:
                    continue
                for name, m in res.items():
                    records.append(dict(dataset=ds, perturbation=pert, layer=L, sentence_idx=sid,
                                        intervention=name, bleu_surface=r["bleu_rec"], **m))
            patcher.remove()
            print(f"[{ds}/{pert} L{L}] {len(records)} rows", flush=True)
            pd.DataFrame(records).to_csv(args.out, index=False)
        del model
        torch.cuda.empty_cache()


def selfcheck(args):
    """(1) HF-centred SAE encode == TransformerLens encode on base GPT-2.
    (2) SAE explained variance on base vs fine-tuned recovery model residuals."""
    from transformer_lens import HookedTransformer
    from transformers import GPT2LMHeadModel, AutoTokenizer
    L = 6
    sae = load_sae(L)
    tl = HookedTransformer.from_pretrained("gpt2").to(device).eval()
    hf = GPT2LMHeadModel.from_pretrained("gpt2").to(device).eval()
    tok = AutoTokenizer.from_pretrained("gpt2")
    text = "The teacher explains the lesson to her students."
    ids = tok.encode(text)
    with torch.no_grad():
        _, cache = tl.run_with_cache(torch.tensor([ids], device=device),
                                     names_filter=f"blocks.{L}.hook_resid_pre")
        tl_f = sae.encode(cache[f"blocks.{L}.hook_resid_pre"])[0]
        p = Patcher(hf, L)
        _, hf_resid, _ = run_prompt(hf, p, ids, want_resid=True)
        hf_f = sae.encode(center(hf_resid))
    print("TL vs HF-centred feature max-abs diff:", (tl_f - hf_f).abs().max().item(),
          "| uncentred diff:", (tl_f - sae.encode(hf_resid)).abs().max().item())
    # The transfer check in Appendix A uses the first 20 bnc_spoken originals, irrespective of corpus order.
    surface = pd.read_csv(f"{RESULTS_DIR}/surface.csv")
    surface = surface.loc[surface["dataset"] == "bnc_spoken"].head(20)
    if len(surface) != 20:
        raise ValueError("The SAE transfer check requires 20 bnc_spoken sentences.")
    print(f"SAE transfer check: {len(surface)} bnc_spoken sentences")
    for ds, pert in [("gutenberg", "fullShuffle"), ("bnc_spoken", "localShuffle")]:
        try:
            tok2, m2 = load_recovery(ds, pert)
        except Exception as exc:  # e.g. corrupt cached weights
            print(f"{ds}/{pert}: could not load ({type(exc).__name__}: {str(exc)[:80]})")
            continue
        p2 = Patcher(m2, L)
        evs = []
        for _, r in surface.iterrows():
            b = build_prompt(tok2, str(r["original"]))
            if b is None:
                continue
            _, res, _ = run_prompt(m2, p2, b[0], want_resid=True)
            evs.append(explained_variance(sae, res, (b[1], b[2])))
        print(f"{ds}/{pert} recovery model: SAE explained variance (L{L}) = {np.mean(evs):.3f}")
        p2.remove()
    ev_base = []
    for _, r in surface.iterrows():
        b = build_prompt(tok, str(r["original"]))
        if b is None:
            continue
        p3 = Patcher(hf, L)
        _, res, _ = run_prompt(hf, p3, b[0], want_resid=True)
        p3.remove()
        ev_base.append(explained_variance(sae, res, (b[1], b[2])))
    print(f"base gpt2 on the same prompts: SAE explained variance (L{L}) = {np.mean(ev_base):.3f}")


# ----------------------------------------------------------------------------- summary
def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    meds = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return tuple(np.percentile(meds, [2.5, 97.5]))


def summarize(args):
    from scipy import stats
    df = pd.concat([pd.read_csv(f) for f in args.out.split(",")], ignore_index=True)  # --out a.csv,b.csv
    wide = df.pivot_table(index=["dataset", "perturbation", "layer", "sentence_idx"],
                          columns="intervention", values=["nll", "bleu_dec", "em_dec"])
    wide = wide.dropna(subset=[("nll", "none"), ("nll", "clean")])
    head = wide[("nll", "none")] - wide[("nll", "clean")]
    wide[("headroom", "")] = head
    sev = {"headroom>0.05": head > 0.05, f"headroom>{args.min_headroom}": head > args.min_headroom}

    def closed(sub, iv):  # fraction of the none->clean gap closed (1 = fully repaired)
        return (sub[("nll", "none")] - sub[("nll", iv)]) / (sub[("nll", "none")] - sub[("nll", "clean")])

    def fmt(x):
        lo, hi = boot_ci(x)
        return f"{np.nanmedian(x):+.3f} [{lo:+.3f},{hi:+.3f}]"

    print("\n=== sample sizes and headroom (nll[none]-nll[clean], nats/token) ===")
    for key, sub in wide.groupby(level=["perturbation", "layer"]):
        h = sub[("headroom", "")]
        print(f"{key[0]:15s} L{key[1]:<2d} n={len(sub):4d} median headroom={h.median():.3f} "
              f"frac>{args.min_headroom}={(h > args.min_headroom).mean():.2f}")

    for label, mask in sev.items():
        print(f"\n=== REPAIR, {label}: median fraction of headroom closed [95% CI]; win = real beats control ===")
        for key, sub in wide[mask].groupby(level=["perturbation", "layer"]):
            if len(sub) < 10:
                continue
            line = f"{key[0]:15s} L{key[1]:<2d} n={len(sub):4d}"
            for iv, ctrls in (("noise", ["ctrl_noise_mass", "ctrl_dir_noise"]),
                              ("lost", ["ctrl_lost", "ctrl_dir_lost"]),
                              ("both", ["ctrl_dir_both"])):
                line += f" | {iv} {fmt(closed(sub, iv))}"
                for c in ctrls:
                    win = (sub[("nll", c)] > sub[("nll", iv)]).mean()
                    line += f"  vs {c} {fmt(closed(sub, c))} win={win:.2f}"
            print(line)

    print("\n=== DOSE-RESPONSE (headroom closed by `both`, real/random-direction), high-headroom only ===")
    alphas = sorted({float(i.split("_a")[1]) for i in df.intervention.unique() if i.startswith("both_a")} | {1.0})
    for key, sub in wide[sev[f"headroom>{args.min_headroom}"]].groupby(level=["perturbation", "layer"]):
        if len(sub) < 10:
            continue
        cells = []
        for a in alphas:
            real, ctrl = ("both", "ctrl_dir_both") if a == 1.0 else (f"both_a{a:g}", f"ctrl_dir_both_a{a:g}")
            cells.append(f"a={a:g}: {closed(sub, real).median():+.2f}/{closed(sub, ctrl).median():+.2f}")
        print(f"{key[0]:15s} L{key[1]:<2d} " + "  ".join(cells))

    print("\n=== DECODING (greedy): mean BLEU / EM vs Original, perturbed prompt patched ===")
    for key, sub in wide.groupby(level=["perturbation", "layer"]):
        cells = []
        for iv in ("none", "noise", "both", "ctrl_dir_both", "ctrl_noise_mass", "oracle", "clean"):
            if ("bleu_dec", iv) in sub.columns:
                cells.append(f"{iv}: {sub[('bleu_dec', iv)].mean():.3f}/{sub[('em_dec', iv)].mean():.2f}")
        print(f"{key[0]:15s} L{key[1]:<2d} " + "  ".join(cells))

    print("\n=== DAMAGE: inject NOISE into the Original prompt; nll increase vs controls ===")
    for key, sub in wide.groupby(level=["perturbation", "layer"]):
        d = lambda iv: sub[("nll", iv)] - sub[("nll", "clean")]
        win = (d("inject_noise") > d("ctrl_inject")).mean()
        print(f"{key[0]:15s} L{key[1]:<2d} n={len(sub):4d} dNLL real {fmt(d('inject_noise'))}  "
              f"ctrl {fmt(d('ctrl_inject'))}  dir {fmt(d('ctrl_dir_inject'))}  win(real>ctrl)={win:.2f}")

    ev = df[df.intervention == "none"].groupby(["perturbation", "layer"])["sae_ev"].median()
    print("\n=== SAE explained variance on the recovery model's residuals (median) ===")
    print(ev.round(3).unstack().to_string())

    print("\n=== does repair track text recovery? Spearman(headroom closed by `both`, surface BLEU) ===")
    bleu = df.groupby(["dataset", "perturbation", "layer", "sentence_idx"])["bleu_surface"].first()
    x = closed(wide[sev[f"headroom>{args.min_headroom}"]], "both").rename("c").to_frame().join(bleu)
    for p, s in x.groupby(level="perturbation"):
        rho, pv = stats.spearmanr(s["c"], s["bleu_surface"], nan_policy="omit")
        print(f"{p:15s} n={len(s)} rho={rho:+.3f} p={pv:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="3,6,9")
    ap.add_argument("--n", type=int, default=200, help="sentences per (dataset, perturbation)")
    ap.add_argument("--k-ctrl", type=int, default=3)
    ap.add_argument("--alphas", default="0.5,2")
    ap.add_argument("--perturbations", default="", help="comma list to restrict, e.g. fullShuffle,localShuffle")
    ap.add_argument("--datasets", default="", help="comma list to restrict, e.g. gutenberg")
    ap.add_argument("--max-tokens", type=int, default=160, help="skip prompts longer than this")
    ap.add_argument("--min-headroom", type=float, default=0.5, help="nats/token for the high-headroom subset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck(a)
    else:
        if not a.summarize:
            run(a)
        summarize(a)
