"""A modern observer: Gemma-2-2B with Gemma Scope residual SAEs (reviewer point W8, Tier 3).

Repeats the core analyses of the paper with a second, larger and more recent observer and SAE
family, on the same Original / Perturbed / Recovered texts (the recovery models are unchanged):

  1. recovery and contamination rates, J(O,I) and J(O,R) at every layer (RQ1, RQ2);
  2. the chance level (an unrelated Original of the same dataset within two words in length)
     and the minimal edit (one adjacent word pair swapped), both as replacements for the
     Recovered text with O and I fixed, as in null_calibration.py, so that the depth profile can
     be rescaled per layer and compared with a one-word edit (RQ2, check 3);
  3. the tokenization check: PartialReverse read as space-separated and as joined text (check 4);
  4. the matched raw-residual baseline: cosine of the residuals pooled over the same positions,
     raw, centered and standardized (check 2).

Gemma Scope SAEs (canonical, width 16k) read blocks.{L}.hook_resid_post for L = 0..25. Pooling,
threshold and marker mask follow the GPT-2 pipeline: BOS excluded, markers excluded (both their
bare and after-a-space token forms, found with Gemma's own tokenizer), mean over kept positions,
active = pooled activation > THRESHOLD_VALUE. Gemma Scope SAEs use JumpReLU, so every nonzero
token activation is already above a learned threshold.

Requires access to the gated google/gemma-2-2b weights (accept the licence on Hugging Face with
the account of the token in ~/.cache/huggingface/token).

Run from the repository root (GPU):
    RESULTS_DIR=results/N999_mean_joined python src/gemma_observer.py
    RESULTS_DIR=results/N999_mean_joined python src/gemma_observer.py --n 20 --layers 0,12,25   # smoke test
Output: $RESULTS_DIR/gemma_observer.csv (one row per sentence and layer) and
        $RESULTS_DIR/gemma_marker_check.csv
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sae_lens import SAE
from transformer_lens import HookedTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import THRESHOLD_VALUE
from keep_mask import marker_sequences

RESULTS = Path(os.environ.get("RESULTS_DIR", "results/N999_mean_joined"))
MODEL = "gemma-2-2b"
RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_ID = "layer_{layer}/width_16k/canonical"
N_LAYERS = 26
MAXLEN = 128
device = "cuda" if torch.cuda.is_available() else "cpu"


def swap_adjacent(words, rng):
    if len(words) < 2:
        return None
    i = int(rng.integers(0, len(words) - 1))
    out = list(words)
    out[i], out[i + 1] = out[i + 1], out[i]
    return None if out == words else out


def keep_mask(ids, seqs, bos_id):
    keep = np.ones(len(ids), dtype=bool)
    if ids and ids[0] == bos_id:
        keep[0] = False
    for seq in seqs:
        n = len(seq)
        for i in range(len(ids) - n + 1):
            if tuple(ids[i:i + n]) == seq:
                keep[i:i + n] = False
    return keep


class Observer:
    def __init__(self, layers):
        self.model = HookedTransformer.from_pretrained(MODEL, device=device, dtype=torch.bfloat16).eval()
        self.tok = self.model.tokenizer
        self.seqs = [tuple(s) for s in marker_sequences(self.tok) if len(s)]
        self.saes, self.hooks = {}, {}
        for L in layers:
            res = SAE.from_pretrained(release=RELEASE, sae_id=SAE_ID.format(layer=L), device=device)
            sae = (res[0] if isinstance(res, tuple) else res).eval()
            meta = getattr(sae.cfg, "metadata", None)
            self.hooks[L] = getattr(meta, "hook_name", None) or getattr(sae.cfg, "hook_name")
            self.saes[L] = sae
        self.cache = {}

    @torch.no_grad()
    def encode(self, text):
        """{layer: sorted int array of active features}, {layer: pooled residual (float32)}, n_masked."""
        text = str(text)
        if text in self.cache:
            return self.cache[text]
        toks = self.model.to_tokens(text)[:, :MAXLEN]
        ids = toks[0].tolist()
        keep = keep_mask(ids, self.seqs, self.tok.bos_token_id)
        if keep.sum() == 0:
            self.cache[text] = None
            return None
        k = torch.tensor(keep, device=device)
        _, cache = self.model.run_with_cache(toks, names_filter=list(set(self.hooks.values())))
        sets, raw = {}, {}
        for L, sae in self.saes.items():
            r = cache[self.hooks[L]][0].float()
            raw[L] = r[k].mean(0).cpu().numpy()
            f = sae.encode(r)[k].mean(0)
            sets[L] = torch.where(f > THRESHOLD_VALUE)[0].cpu().numpy().astype(np.int32)
        out = (sets, raw, int((~keep[1:]).sum()))
        self.cache[text] = out
        return out


def rates(O, I, F):
    lost, noise = np.setdiff1d(O, I), np.setdiff1d(I, O)
    rec = len(np.intersect1d(lost, F)) / len(lost) if len(lost) else np.nan
    cont = len(np.intersect1d(noise, F)) / len(noise) if len(noise) else np.nan
    novel = len(np.setdiff1d(np.setdiff1d(F, O), I)) / len(F) if len(F) else np.nan
    return rec, cont, novel, len(lost), len(noise)


def jac(a, b):
    u = len(np.union1d(a, b))
    return len(np.intersect1d(a, b)) / u if u else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="sentences per condition (0 = all)")
    ap.add_argument("--layers", default="", help="comma list (default: all 26)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS / "gemma_observer.csv"))
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(N_LAYERS))

    df = pd.read_csv(RESULTS / "surface.csv")
    df["sentence_idx"] = np.arange(len(df))                     # = dataset.csv sentence_idx
    if args.n:
        df = (df.groupby(["dataset", "perturbation"], group_keys=False)
                .apply(lambda g: g.sample(min(args.n, len(g)), random_state=args.seed)))
    pools = {d: sorted(set(g.original.astype(str))) for d, g in df.groupby("dataset")}
    pool_len = {d: np.array([len(t.split()) for t in p]) for d, p in pools.items()}

    obs = Observer(layers)
    print(f"marker token sequences: {obs.seqs}", flush=True)
    rows, marker_rows, t0 = [], [], time.time()
    for k, r in enumerate(df.itertuples(index=False)):
        rng = np.random.default_rng(args.seed * 100_003 + int(r.sentence_idx))
        o, i, rec = str(r.original), str(r.impossible), str(r.recovered) if isinstance(r.recovered, str) else ""
        O, I, R = obs.encode(o), obs.encode(i), obs.encode(rec if rec.strip() else ".")
        if O is None or I is None or R is None:
            continue
        n_markers = i.count("\U0001F141") + i.count("\U0001F142") + i.count("\U0001F13F")
        marker_rows.append((r.dataset, r.perturbation, int(r.sentence_idx), n_markers, I[2]))
        refs = {"R": R}
        sw = swap_adjacent(o.split(), rng)
        if sw is not None:
            refs["S"] = obs.encode(" ".join(sw))
        pool, lens = pools[r.dataset], pool_len[r.dataset]
        cand = np.where(np.abs(lens - len(o.split())) <= 2)[0]
        cand = np.array([c for c in cand if pool[c] != o])
        if len(cand):
            refs["U"] = obs.encode(pool[int(rng.choice(cand))])
        Is = None
        if r.perturbation == "partialReverse" and isinstance(getattr(r, "impossible_spaced", None), str):
            Is = obs.encode(r.impossible_spaced)
        for L in layers:
            row = {"dataset": r.dataset, "perturbation": r.perturbation, "sentence_idx": int(r.sentence_idx),
                   "layer": L, "n_O": len(O[0][L]), "J_OI": jac(O[0][L], I[0][L])}
            for name, F in refs.items():
                if F is None:
                    continue
                rr, cc, nv, nl, nn = rates(O[0][L], I[0][L], F[0][L])
                row.update({f"rec_{name}": rr, f"cont_{name}": cc, f"novel_{name}": nv,
                            f"J_O{name}": jac(O[0][L], F[0][L])})
                row.update({"n_lost": nl, "n_noise": nn})
            if Is is not None:
                row["J_OIs"] = jac(O[0][L], Is[0][L])
                rr, cc, _, nl, nn = rates(O[0][L], Is[0][L], R[0][L])
                row.update({"rec_R_spaced": rr, "cont_R_spaced": cc, "n_lost_spaced": nl, "n_noise_spaced": nn})
            for name, F in (("I", I), ("R", R)):
                a, b = O[1][L], F[1][L]
                row[f"raw_O{name}"] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            rows.append(row)
        if k % 200 == 0:
            print(f"{k}/{len(df)} rows, {time.time() - t0:.0f}s, cache {len(obs.cache)}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    out = pd.DataFrame(rows)

    texts_of = {int(r.sentence_idx): (str(r.original), str(r.impossible),
                str(r.recovered) if isinstance(r.recovered, str) and r.recovered.strip() else ".")
                for r in df.itertuples(index=False)}
    # centered / standardized raw cosine: per-layer mean and sd over all pooled O, I, R vectors
    for L in layers:
        texts = {str(t) for t in df.original} | {str(t) for t in df.impossible} | \
                {str(t) if isinstance(t, str) and t.strip() else "." for t in df.recovered}
        V = np.stack([obs.cache[t][1][L] for t in texts if obs.cache.get(t) is not None])
        mu, sd = V.mean(0), V.std(0) + 1e-6
        m = out.layer == L
        for name, col in (("I", "impossible"), ("R", "recovered")):
            cc, cz = [], []
            for sid in out.loc[m, "sentence_idx"]:
                o_t, t = texts_of[sid][0], texts_of[sid][1 if col == "impossible" else 2]
                a, b = obs.cache[o_t][1][L] - mu, obs.cache[t][1][L] - mu
                cc.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)))
                a, b = a / sd, b / sd
                cz.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)))
            out.loc[m, f"rawc_O{name}"], out.loc[m, f"rawz_O{name}"] = cc, cz
    out.to_csv(args.out, index=False)
    mk = pd.DataFrame(marker_rows, columns=["dataset", "perturbation", "sentence_idx", "n_markers", "n_masked"])
    mk.to_csv(RESULTS / "gemma_marker_check.csv", index=False)
    print(f"saved {len(out)} rows -> {args.out} ({time.time() - t0:.0f}s)")
    print("marker tokens masked per marker (median by perturbation):")
    sub = mk[mk.n_markers > 0]
    print((sub.n_masked / sub.n_markers).groupby(sub.perturbation).describe().round(2).to_string())


if __name__ == "__main__":
    main()
