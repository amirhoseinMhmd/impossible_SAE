"""Re-analysis of a published SAE comparison: cross-lingual feature sharing by layer (Tier 3).

Lindsey et al. (2025, "On the Biology of a Large Language Model", multilingual circuits) measure,
per layer, the intersection over union of the features active on a text and on its translation,
compare it with unrelated text pairs, and conclude that middle layers are more language-agnostic
and that sharing grows with model scale. Their model (Claude 3.5 Haiku) and transcoders are not
public, so we apply the same measurement to Gemma-2-2B and Gemma-2-9B with Gemma Scope residual
SAEs, and then apply the paper's checks:

  chance      J of the English sentence with an unrelated, length-matched sentence in the other
              language (the baseline the original analysis uses), and with an unrelated English
              sentence; plus the Jaccard expected for random sets of the observed sizes
  rescaling   (J_T - J_U) / (1 - J_U) per layer: the SAEs of different layers differ in sparsity,
              so raw overlap and its difference to the baseline are not comparable across layers
  minimal     one adjacent word pair swapped in the English sentence
  no SAE      centered cosine of mean-pooled residuals, translation vs unrelated pair

Two definitions of an active feature: "mean" (mean-pooled activation > THRESHOLD_VALUE over
non-BOS positions, as in our pipeline) and "any" (active at any non-BOS position, closer to a
set of features active on a text).

Data: WMT22 general test sets (haoranxu/WMT22-Test, en-de, en-ru, en-zh), English-source
sentences of 5-40 words with professional translations.

Run (GPU):
    python src/crosslingual_overlap.py --model gemma-2-2b --n 500
    python src/crosslingual_overlap.py --model gemma-2-9b --n 500
Output: results/crosslingual/overlap_{model}.csv (one row per sentence pair, layer and pooling)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sae_lens import SAE
from transformer_lens import HookedTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import THRESHOLD_VALUE

CFG = {
    "gemma-2-2b": ("gemma-scope-2b-pt-res-canonical", 26),
    "gemma-2-9b": ("gemma-scope-9b-pt-res-canonical", 42),
}
PAIRS = ["en-de", "en-ru", "en-zh"]
MAXLEN = 128
OUT = Path("results/crosslingual")
device = "cuda" if torch.cuda.is_available() else "cpu"


def swap_adjacent(words, rng):
    if len(words) < 2:
        return None
    i = int(rng.integers(0, len(words) - 1))
    out = list(words)
    out[i], out[i + 1] = out[i + 1], out[i]
    return None if out == words else " ".join(out)


class Encoder:
    def __init__(self, model, layers):
        release, _ = CFG[model]
        # Without weight processing the residual stream is the same (checked on Gemma-2-2B: 0.3%
        # relative difference in bf16, identical SAE reconstruction), and the 9B model fits in
        # host memory while loading.
        self.model = HookedTransformer.from_pretrained_no_processing(model, device=device,
                                                                     dtype=torch.bfloat16).eval()
        self.saes, self.hooks = {}, {}
        for L in layers:
            res = SAE.from_pretrained(release=release, sae_id=f"layer_{L}/width_16k/canonical", device=device)
            sae = (res[0] if isinstance(res, tuple) else res).eval()
            meta = getattr(sae.cfg, "metadata", None)
            self.hooks[L] = getattr(meta, "hook_name", None) or sae.cfg.hook_name
            self.saes[L] = sae
        self.n_feat = next(iter(self.saes.values())).cfg.d_sae

    @torch.no_grad()
    def __call__(self, text):
        toks = self.model.to_tokens(str(text))[:, :MAXLEN]
        _, cache = self.model.run_with_cache(toks, names_filter=list(set(self.hooks.values())))
        out = {}
        for L, sae in self.saes.items():
            r = cache[self.hooks[L]][0, 1:].float()          # drop BOS
            f = sae.encode(r)
            out[L] = {"mean": torch.where(f.mean(0) > THRESHOLD_VALUE)[0].cpu().numpy(),
                      "any": torch.where((f > 0).any(0))[0].cpu().numpy(),
                      "raw": r.mean(0).cpu().numpy()}
        return out


def jac(a, b):
    u = len(np.union1d(a, b))
    return len(np.intersect1d(a, b)) / u if u else np.nan


def random_jac(a, b, n):
    """Expected Jaccard of independent random sets of sizes a and b out of n features."""
    inter = a * b / n
    return inter / (a + b - inter) if a + b else np.nan


def load_pairs(n, rng):
    rows = []
    for pair in PAIRS:
        tgt = pair.split("-")[1]
        d = load_dataset("haoranxu/WMT22-Test", pair, split="test")
        items = [(x[pair]["en"], x[pair][tgt]) for x in d]
        items = [(e, t) for e, t in items if 5 <= len(e.split()) <= 40]
        sel = rng.choice(len(items), size=min(n, len(items)), replace=False)
        rows += [(pair, int(k), items[k][0], items[k][1]) for k in sel]
    return pd.DataFrame(rows, columns=["pair", "item", "en", "x"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-2-2b", choices=list(CFG))
    ap.add_argument("--n", type=int, default=500, help="sentence pairs per language pair")
    ap.add_argument("--layers", default="")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    _, n_layers = CFG[args.model]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(n_layers))
    rng = np.random.default_rng(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"overlap_{args.model}.csv"

    df = load_pairs(args.n, rng)
    enc = Encoder(args.model, layers)
    t0 = time.time()
    feats = {}
    for k, r in enumerate(df.itertuples(index=False)):
        feats[("en", k)], feats[("x", k)] = enc(r.en), enc(r.x)
        sw = swap_adjacent(r.en.split(), rng)
        feats[("swap", k)] = enc(sw) if sw else None
        if k % 100 == 0:
            print(f"encoded {k}/{len(df)} ({time.time() - t0:.0f}s)", flush=True)

    # length-matched unrelated partners within the same language pair (by English word count)
    ntok = df.en.str.split().str.len().to_numpy()
    partner = np.full(len(df), -1)
    for pair, g in df.groupby("pair"):
        idx = g.index.to_numpy()
        for i in idx:
            cand = idx[(np.abs(ntok[idx] - ntok[i]) <= 2) & (idx != i)]
            if len(cand):
                partner[i] = int(rng.choice(cand))

    # centered raw cosine: per-layer mean over all English and translated texts
    mu = {L: np.mean([feats[(s, k)][L]["raw"] for k in range(len(df)) for s in ("en", "x")], axis=0)
          for L in layers}

    def ccos(a, b, L):
        a, b = a - mu[L], b - mu[L]
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    rows = []
    for k, r in enumerate(df.itertuples(index=False)):
        j = partner[k]
        E, X, S = feats[("en", k)], feats[("x", k)], feats[("swap", k)]
        for L in layers:
            base = {"pair": r.pair, "item": r.item, "k": k, "layer": L}
            for pool in ("mean", "any"):
                e, x = E[L][pool], X[L][pool]
                row = {**base, "pool": pool, "n_en": len(e), "n_x": len(x),
                       "J_T": jac(e, x), "J_T_rand": random_jac(len(e), len(x), enc.n_feat)}
                if j >= 0:
                    row["J_Ux"] = jac(e, feats[("x", j)][L][pool])
                    row["J_Uen"] = jac(e, feats[("en", j)][L][pool])
                if S is not None:
                    row["J_S"] = jac(e, S[L][pool])
                if pool == "mean":
                    row["cos_T"] = ccos(E[L]["raw"], X[L]["raw"], L)
                    if j >= 0:
                        row["cos_Ux"] = ccos(E[L]["raw"], feats[("x", j)][L]["raw"], L)
                rows.append(row)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    df.to_csv(OUT / f"pairs_{args.model}.csv", index=False)
    print(f"saved {len(rows)} rows -> {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
