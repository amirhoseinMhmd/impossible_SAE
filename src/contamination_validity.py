"""Chance levels of the bigram rates and an external check of SAE contamination.

Follows text_baselines.py (reviewer points N1/N2). Two questions:

1. What do the bigram recovery / contamination rates give for a text that is not a
   genuine recovery? As in null_calibration.py, O and I are kept fixed and R is replaced
   by the Original with one adjacent word pair swapped (swap) or by an unrelated Original
   of the same dataset within two words in length (unrel). Unlike the SAE rates, bigram
   contamination has a chance level near zero, so a higher SAE than bigram contamination
   is not by itself evidence of a perturbation effect.

2. Does SAE contamination carry information beyond text overlap? Within each reordering
   condition, on outputs that are not exact matches, we correlate SAE contamination with
   Dep-F1 and compute its partial Spearman correlation after controlling for bigram
   recovery, bigram contamination and BLEU (rank residuals), plus the increase in R^2 when
   adding the SAE rates to an OLS of Dep-F1 on those text measures.

Requires results/N999_mean/text_baselines.csv (python src/text_baselines.py).
Outputs (results/N999_mean/):
  bigram_floors.csv              mean and median bigram rates per condition and reference
  contamination_validity.csv     Dep-F1 correlations per condition and pooled
Run from the repository root:  python src/contamination_validity.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_baselines import RESULTS, DATASET_CSV, units, perturbed_units, ngrams, rate

SEED = 0


def swap_adjacent(words, rng):
    if len(words) < 2:
        return None
    i = int(rng.integers(0, len(words) - 1))
    out = list(words)
    out[i], out[i + 1] = out[i + 1], out[i]
    return None if out == words else out


def bigram_floors() -> pd.DataFrame:
    cols = ["sentence_idx", "dataset", "perturbation", "original", "impossible",
            "recovered", "is_passthrough"]
    df = (pd.read_csv(DATASET_CSV, usecols=cols)
            .drop_duplicates(["sentence_idx", "dataset", "perturbation"]))
    df = df[~((df.perturbation == "wordHop") & (df.is_passthrough == 1))]
    rng = np.random.default_rng(SEED)
    rows = []
    for (ds, pt), g in df.groupby(["dataset", "perturbation"]):
        pool = g.original.astype(str).tolist()
        lens = np.array([len(t.split()) for t in pool])
        for k, (o, i, r) in enumerate(zip(pool, g.impossible.astype(str), g.recovered.astype(str))):
            go = ngrams(units(o), 2)
            gi = ngrams(perturbed_units(o, i)[0], 2)
            lost, noise = go - gi, gi - go
            if not lost or not noise:
                continue                 # same exclusion rule as the SAE rates
            refs = {"recovered": r}
            sw = swap_adjacent(o.split(), rng)
            if sw is not None:
                refs["swap"] = " ".join(sw)
            cand = np.where(np.abs(lens - lens[k]) <= 2)[0]
            cand = cand[cand != k]
            if len(cand):
                refs["unrelated"] = pool[int(rng.choice(cand))]
            for name, text in refs.items():
                gr = ngrams(units(text), 2)
                rows.append((ds, pt, name, rate(lost & gr, lost), rate(noise & gr, noise)))
    out = pd.DataFrame(rows, columns=["dataset", "perturbation", "ref", "rec_2", "cont_2"])
    g = out.groupby(["dataset", "perturbation", "ref"])[["rec_2", "cont_2"]]
    summary = pd.concat([g.mean().add_suffix("_mean"), g.median().add_suffix("_median"),
                         g.size().rename("n")], axis=1).reset_index()
    summary.to_csv(RESULTS / "bigram_floors.csv", index=False, float_format="%.3f")
    return summary


def rank_residual(y: pd.Series, X: pd.DataFrame) -> pd.Series:
    Xc = sm.add_constant(X.rank())
    yr = y.rank()
    return yr - sm.OLS(yr, Xc).fit().predict(Xc)


def dep_f1_check() -> pd.DataFrame:
    tb = pd.read_csv(RESULTS / "text_baselines.csv")
    dep = (pd.read_csv(DATASET_CSV, usecols=["sentence_idx", "dataset", "perturbation", "dep_f1_rec"])
             .drop_duplicates(["sentence_idx", "dataset", "perturbation"]))
    df = tb.merge(dep, on=["sentence_idx", "dataset", "perturbation"])
    df = df[(df.perturbation != "wordHop") & (df.em_rec < 1)]   # Dep-F1 undefined for WordHop
    text = ["rec_2", "cont_2", "bleu_rec"]
    sae = ["contamination_rate", "recovery_rate"]
    groups = list(df.groupby(["dataset", "perturbation"])) + [(("pooled", "all"), df)]
    rows = []
    for (ds, pt), g in groups:
        g = g[text + sae + ["dep_f1_rec"]].dropna()
        if len(g) < 30:
            continue
        rho_sae, _ = spearmanr(g.contamination_rate, g.dep_f1_rec)
        rho_txt, _ = spearmanr(g.cont_2, g.dep_f1_rec)
        prho, p = spearmanr(rank_residual(g.contamination_rate, g[text]),
                            rank_residual(g.dep_f1_rec, g[text]))
        base = sm.OLS(g.dep_f1_rec, sm.add_constant(g[text])).fit()
        full = sm.OLS(g.dep_f1_rec, sm.add_constant(g[text + sae])).fit()
        rows.append({"dataset": ds, "perturbation": pt, "n": len(g),
                     "rho_sae_cont_dep": rho_sae, "rho_bigram_cont_dep": rho_txt,
                     "partial_rho": prho, "p": p,
                     "R2_text": base.rsquared, "dR2_sae": full.rsquared - base.rsquared})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "contamination_validity.csv", index=False, float_format="%.3f")
    return out


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(bigram_floors().round(3).to_string(index=False), "\n")
    print(dep_f1_check().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
