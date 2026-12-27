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

3. (reviewer points W3) Is the comparison fair? Bigram contamination is zero for most outputs, so
   its weak correlation with Dep-F1 is partly a floor effect. dep_f1_check_v2 adds two finer
   no-SAE competitors: chrF (character n-gram F-score against the Original) and the GPT-2
   surprisal of the output (log perplexity under the same GPT-2, no SAE), which is the natural
   control for "the observer finds this text unnatural". It tests whether SAE contamination
   correlates with Dep-F1 more strongly than each competitor (Steiger's test for dependent
   correlations, Meng et al. 1992, on Fisher-transformed Spearman rho) and recomputes the
   partial correlation controlling for all text measures together. The controls (CONTROLS) also
   include text length and unigram overlap: longer texts can have both higher contamination and
   lower Dep-F1. Unigram recovery / contamination are undefined for most reorderings (no word is
   lost), so unigram overlap is the Jaccard similarity of the Original and the output.

Requires results/N999_mean/text_baselines.csv (python src/text_baselines.py).
Outputs (results/N999_mean/):
  bigram_floors.csv              mean and median bigram rates per condition and reference
  contamination_validity.csv     Dep-F1 correlations per condition and pooled
  contamination_validity_v2.csv  the same with chrF and GPT-2 surprisal, Steiger tests
Run from the repository root:  python src/contamination_validity.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm, spearmanr
from sacrebleu.metrics import CHRF

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_baselines import RESULTS, DATASET_CSV, units, perturbed_units, ngrams, rate

SEED = 0
# text measures without length and unigram overlap, and the full set used in the paper
BASE_CONTROLS = ["rec_2", "cont_2", "bleu_rec", "chrf", "surprisal"]
CONTROLS = BASE_CONTROLS + ["J_RO_1", "log_len_orig", "log_len_rec"]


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


def partial_spearman(g: pd.DataFrame, x: str, y: str, controls: list[str]) -> tuple[float, float]:
    return spearmanr(rank_residual(g[x], g[controls]), rank_residual(g[y], g[controls]))


def add_text_controls(df: pd.DataFrame) -> pd.DataFrame:
    """chrF, surprisal and log token counts; needs original, recovered and ppl_rec."""
    df = df.copy()
    chrf = CHRF()
    df["chrf"] = [chrf.sentence_score(str(r), [str(o)]).score / 100
                  for o, r in zip(df.original, df.recovered)]
    df["surprisal"] = np.log(df.ppl_rec)          # mean token NLL of the output under GPT-2
    for col, text in [("log_len_orig", df.original), ("log_len_rec", df.recovered)]:
        df[col] = np.log([max(len(units(t)), 1) for t in text])
    return df


def load_nonexact() -> pd.DataFrame:
    """Non-exact outputs of the reordering conditions with Dep-F1 and all text controls."""
    tb = pd.read_csv(RESULTS / "text_baselines.csv")
    cols = ["sentence_idx", "dataset", "perturbation", "dep_f1_rec", "ppl_rec", "original", "recovered"]
    ds = (pd.read_csv(DATASET_CSV, usecols=cols)
            .drop_duplicates(["sentence_idx", "dataset", "perturbation"]))
    df = tb.merge(ds, on=["sentence_idx", "dataset", "perturbation"])
    return add_text_controls(df[(df.perturbation != "wordHop") & (df.em_rec < 1)])


def steiger(r1: float, r2: float, r12: float, n: int) -> tuple[float, float]:
    """Meng, Rosenthal & Rubin (1992): are corr(x1,y)=r1 and corr(x2,y)=r2 different, given
    corr(x1,x2)=r12? Returns (z, two-sided p)."""
    rm2 = (r1 ** 2 + r2 ** 2) / 2
    f = min((1 - r12) / (2 * (1 - rm2)), 1.0)
    h = (1 - f * rm2) / (1 - rm2)
    z = (np.arctanh(r1) - np.arctanh(r2)) * np.sqrt((n - 3) / (2 * (1 - r12) * h))
    return z, 2 * norm.sf(abs(z))


def dep_f1_table(df: pd.DataFrame) -> pd.DataFrame:
    competitors = ["cont_2", "chrf", "surprisal", "bleu_rec"]
    controls = CONTROLS
    groups = list(df.groupby(["dataset", "perturbation"])) + [(("pooled", "all"), df)]
    rows = []
    for (d, pt), g in groups:
        g = g[["contamination_rate", "recovery_rate", "dep_f1_rec"] + controls].dropna()
        if len(g) < 30:
            continue
        n = len(g)
        r_sae = spearmanr(g.contamination_rate, g.dep_f1_rec)[0]
        row = {"dataset": d, "perturbation": pt, "n": n, "rho_sae_cont": r_sae,
               "zero_share_cont_2": float((g.cont_2 == 0).mean())}
        for c in competitors:
            r_c = spearmanr(g[c], g.dep_f1_rec)[0]
            r12 = spearmanr(g.contamination_rate, g[c])[0]
            # compare magnitudes: both measures are oriented so that higher = worse output
            sgn = -1 if c in ("chrf", "bleu_rec") else 1
            z, p = steiger(r_sae, sgn * r_c, sgn * r12, n)
            row.update({f"rho_{c}": r_c, f"steiger_z_{c}": z, f"steiger_p_{c}": p})
        base_rho, base_p = partial_spearman(g, "contamination_rate", "dep_f1_rec", BASE_CONTROLS)
        prho, p = partial_spearman(g, "contamination_rate", "dep_f1_rec", controls)
        base = sm.OLS(g.dep_f1_rec, sm.add_constant(g[controls])).fit()
        full = sm.OLS(g.dep_f1_rec, sm.add_constant(g[controls + ["contamination_rate", "recovery_rate"]])).fit()
        row.update({"partial_rho_base": base_rho, "partial_p_base": base_p,
                    "partial_rho_all": prho, "partial_p_all": p,
                    "R2_text_all": base.rsquared, "dR2_sae_all": full.rsquared - base.rsquared})
        rows.append(row)
    return pd.DataFrame(rows)


def dep_f1_check_v2() -> pd.DataFrame:
    out = dep_f1_table(load_nonexact())
    out.to_csv(RESULTS / "contamination_validity_v2.csv", index=False, float_format="%.6f")
    return out


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(bigram_floors().round(3).to_string(index=False), "\n")
    print(dep_f1_check().round(3).to_string(index=False), "\n")
    print(dep_f1_check_v2().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
