"""Raw residual-stream baseline, matched to the SAE pipeline (reviewer point W2).

raw_baseline.py compared mean-pooled raw residuals with an uncentered cosine and pooled every
position. GPT-2 does not prepend BOS by default, so the first real token, which acts as an
attention sink with a very large norm, entered the pooled vector, and the anisotropy of the
residual stream compressed the cosines (99% of cos(O,I) between 0.97 and 1.00). This version
reads the residuals exactly where the SAE pipeline does:

  - Both pipelines use GPT-2's 1,024 positions, including BOS. BOS is prepended and excluded,
    and the perturbation markers are excluded with the same keep
    mask (keep_mask.py), so the pooled positions are identical to the SAE pipeline's;
  - the observer reads the joined PartialReverse text (RESULTS_DIR=results/N999_mean_joined);
  - besides the raw cosine we report two similarity measures that remove the shared direction:
      cos_c  cosine after subtracting the per-layer mean pooled vector (all texts in the sample)
      cos_z  cosine after also dividing each dimension by its per-layer standard deviation,
             which removes the dominance of GPT-2's few high-variance ("rogue") dimensions.

The sample is the same as raw_baseline.py (250 sentences per condition, random_state=0), with
unchanged WordHop sentences excluded afterwards, as for every feature metric.

Run from the repository root:
    RESULTS_DIR=results/N999_mean_joined python src/raw_baseline_v2.py [--summarize]
Outputs ($RESULTS_DIR):
    raw_baseline_v2.csv          one row per sentence and layer
    raw_baseline_v2_summary.csv  within- and across-condition Spearman correlations with BLEU
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from transformers import GPT2Model, GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keep_mask import build_keep_mask

RESULTS = Path(os.environ.get("RESULTS_DIR", "results/N999_mean_joined"))
SAMPLE = 250
N_LAYERS = 12
MAXLEN = 1024
B = 2000
PERT_ORDER = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]

tok = GPT2TokenizerFast.from_pretrained("gpt2")
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model = GPT2Model.from_pretrained("gpt2").to(dev).eval()
assert model.config.n_positions == MAXLEN


@torch.no_grad()
def pooled(text: str) -> np.ndarray:
    """(12, 768) mean-pooled resid_pre over the positions the SAE pipeline keeps."""
    ids = [tok.bos_token_id] + tok.encode(str(text))[:MAXLEN - 1]
    keep = build_keep_mask(ids)
    if not keep.any():
        raise ValueError("No positions remain after masking BOS and perturbation markers")
    hs = model(torch.tensor([ids], device=dev), output_hidden_states=True).hidden_states
    k = keep.to(dev)
    return torch.stack([hs[L][0][k].mean(0) for L in range(N_LAYERS)]).float().cpu().numpy()


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.clip(den, 1e-8, None)


def main():
    df = pd.read_csv(RESULTS / "surface.csv")
    df["sentence_idx"] = np.arange(len(df))                   # = dataset.csv sentence_idx
    df["is_passthrough"] = df.impossible.astype(str).str.strip() == df.original.astype(str).str.strip()
    df = pd.concat([g.sample(min(SAMPLE, len(g)), random_state=0)
                    for _, g in df.groupby(["dataset", "perturbation"])])
    df = df[~((df.perturbation == "wordHop") & df.is_passthrough)].copy()
    print(f"{len(df)} sentences on {dev}", flush=True)

    vecs = {c: np.zeros((len(df), N_LAYERS, 768), dtype=np.float32) for c in "OIR"}
    cache = {}
    for k, texts in enumerate(zip(df.original, df.impossible, df.recovered)):
        for col, text in zip("OIR", texts):
            if text not in cache:
                cache[text] = pooled(text)
            vecs[col][k] = cache[text]
        if k % 250 == 0:
            print(k, flush=True)

    allv = np.concatenate([vecs[c] for c in "OIR"])          # (3n, 12, 768)
    mu, sd = allv.mean(0), allv.std(0) + 1e-6
    cen = {c: vecs[c] - mu for c in "OIR"}
    std = {c: (vecs[c] - mu) / sd for c in "OIR"}

    rows = []
    for L in range(N_LAYERS):
        rows.append(pd.DataFrame({
            "dataset": df.dataset.values, "perturbation": df.perturbation.values,
            "sentence_idx": df.sentence_idx.values, "layer": L, "bleu_rec": df.bleu_rec.values,
            "cos_OI": cos(vecs["O"][:, L], vecs["I"][:, L]), "cos_OR": cos(vecs["O"][:, L], vecs["R"][:, L]),
            "cosc_OI": cos(cen["O"][:, L], cen["I"][:, L]), "cosc_OR": cos(cen["O"][:, L], cen["R"][:, L]),
            "cosz_OI": cos(std["O"][:, L], std["I"][:, L]), "cosz_OR": cos(std["O"][:, L], std["R"][:, L]),
        }))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(RESULTS / "raw_baseline_v2.csv", index=False)
    summarize(out)


def summarize(out: pd.DataFrame) -> None:
    # layer-averaged per sentence, joined with the layer-averaged SAE overlap J(O,R)
    sent = out.groupby(["dataset", "perturbation", "sentence_idx"]).mean(numeric_only=True).reset_index()
    ds = pd.read_csv(RESULTS / "dataset.csv", usecols=["sentence_idx", "J_orig_rec", "em_rec"])
    # Identical texts have cosine 1. Floating-point variation around 1 otherwise
    # breaks Spearman ties arbitrarily, particularly in high-exact-match conditions.
    exact = ds.loc[ds.em_rec.eq(1), "sentence_idx"].unique()
    sent.loc[sent.sentence_idx.isin(exact), ["cos_OR", "cosc_OR", "cosz_OR"]] = 1.0
    sent = sent.merge(ds.groupby("sentence_idx").J_orig_rec.mean().rename("J_OR").reset_index(),
                      on="sentence_idx", how="left")

    print("spread of layer-averaged similarity to the Perturbed text (P1, P99):")
    for c in ["cos_OI", "cosc_OI", "cosz_OI"]:
        print(f"  {c}: {np.nanpercentile(sent[c], 1):.3f} .. {np.nanpercentile(sent[c], 99):.3f}")

    measures = ["J_OR", "cos_OR", "cosc_OR", "cosz_OR"]
    rng = np.random.default_rng(0)
    summ = []
    for (d, p), g in sent.groupby(["dataset", "perturbation"]):
        row = {"dataset": d, "perturbation": p, "n": len(g)}
        g = g[measures + ["bleu_rec"]].dropna()
        for m in measures:
            row[f"rho_{m}_bleu"] = spearmanr(g[m], g.bleu_rec)[0]
        # paired bootstrap of rho(J_OR) minus the best raw rho, resampling sentences
        best = max(measures[1:], key=lambda m: row[f"rho_{m}_bleu"])
        a = g[["J_OR", best, "bleu_rec"]].to_numpy()
        diffs = []
        for _ in range(B):
            b = a[rng.integers(0, len(a), len(a))]
            diffs.append(spearmanr(b[:, 0], b[:, 2])[0] - spearmanr(b[:, 1], b[:, 2])[0])
        row.update({"best_raw": best, "diff_vs_best_raw": row["rho_J_OR_bleu"] - row[f"rho_{best}_bleu"],
                    "diff_ci_lo": np.nanpercentile(diffs, 2.5), "diff_ci_hi": np.nanpercentile(diffs, 97.5)})
        summ.append(row)
    cm = sent.groupby(["dataset", "perturbation"])[measures + ["bleu_rec"]].mean()
    row = {"dataset": "across conditions (means)", "perturbation": "all", "n": len(cm)}
    for m in measures:
        row[f"rho_{m}_bleu"] = spearmanr(cm[m], cm.bleu_rec)[0]
    summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(RESULTS / "raw_baseline_v2_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    if "--summarize" in sys.argv:
        summarize(pd.read_csv(RESULTS / "raw_baseline_v2.csv"))
    else:
        main()
