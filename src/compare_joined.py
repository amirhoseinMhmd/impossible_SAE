"""Robustness check: PartialReverse with tokens joined back into text vs. the space-separated run.

Compares results/N999_mean/dataset.csv (observer reads the space-separated Perturbed string) with
results/N999_mean_joined/dataset.csv (src/join_perturbed.py). Only the Perturbed features of
PartialReverse should differ; every other condition is checked to be identical.

Computed the same way as in the paper: rates are averaged over layers per sentence (sentences with
an empty Lost or Noise set at every layer drop out), Table 3 uses condition means, Table 6 the
EM split, and the Dep-F1 check mirrors contamination_validity.dep_f1_check with the bigram rates
of text_baselines.csv (text-only, unaffected by the observer input).

Usage:  python src/compare_joined.py
Output: results/N999_mean_joined/joined_vs_spaced.csv (long format: metric, dataset, spaced, joined)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

SPACED = Path("results/N999_mean")
JOINED = Path("results/N999_mean_joined")
COLS = ["sentence_idx", "layer", "dataset", "perturbation", "em_rec", "dep_f1_rec",
        "n_lost", "n_noise", "recovery_rate", "contamination_rate", "J_orig_imp", "J_orig_rec"]


def load(run):
    return pd.read_csv(run / "dataset.csv", usecols=COLS)


def per_sentence(d):
    return (d.groupby(["dataset", "perturbation", "sentence_idx"])
             .agg(rr=("recovery_rate", "mean"), cr=("contamination_rate", "mean"),
                  em=("em_rec", "first"), dep=("dep_f1_rec", "first")).reset_index())


def rank_residual(y, X):
    Xc = sm.add_constant(X.rank())
    yr = y.rank()
    return yr - sm.OLS(yr, Xc).fit().predict(Xc)


def summarize(d, tb):
    rows = []
    add = lambda m, ds, v: rows.append(dict(metric=m, dataset=ds, value=float(v)))
    s = per_sentence(d)
    pr = d[d.perturbation == "partialReverse"]
    sp = s[s.perturbation == "partialReverse"]
    for ds, g in pr.groupby("dataset"):
        for L in (0, 3, 6, 9, 11):
            gl = g[g.layer == L]
            add(f"J(O,I) L{L}", ds, gl.J_orig_imp.mean())
            add(f"J(O,R) L{L}", ds, gl.J_orig_rec.mean())
        for L in (3, 6, 9):
            gl = g[g.layer == L]
            add(f"|Lost| median L{L}", ds, gl.n_lost.median())
            add(f"|Noise| median L{L}", ds, gl.n_noise.median())
        add("|Lost| median (all layers)", ds, g.n_lost.median())
        add("|Lost| P10", ds, g.n_lost.quantile(.1))
        add("|Lost| P90", ds, g.n_lost.quantile(.9))
        add("share sentence-layers |Lost|<=5", ds, (g.n_lost <= 5).mean())
    for ds, g in sp.groupby("dataset"):
        add("recovery mean (Table 3)", ds, g.rr.mean())
        add("contamination mean (Table 3)", ds, g.cr.mean())
        add("recovery median", ds, g.rr.median())
        add("contamination median", ds, g.cr.median())
        e0 = g[g.em < 1]
        add("recovery median, EM=0", ds, e0.rr.median())
        add("recovery mean, EM=0", ds, e0.rr.mean())
        add("n sentences in rates", ds, g.rr.notna().sum())

    # across the eight conditions: SAE contamination vs bigram contamination (condition means)
    m = s.groupby(["dataset", "perturbation"])[["rr", "cr"]].mean()
    t = tb.groupby(["dataset", "perturbation"])[["rec_2", "cont_2", "bleu_rec"]].mean()
    j = m.join(t)
    add("rho(SAE cont, bigram cont), 8 conditions", "all", spearmanr(j.cr, j.cont_2)[0])
    add("rho(SAE rec, bigram rec), 8 conditions", "all", spearmanr(j.rr, j.rec_2)[0])
    add("rho(SAE rec, BLEU), 8 conditions", "all", spearmanr(j.rr, j.bleu_rec)[0])

    # Dep-F1 check for PartialReverse (non-exact outputs), as in contamination_validity.py
    text = ["rec_2", "cont_2", "bleu_rec"]
    x = sp.merge(tb[["sentence_idx", "dataset", "perturbation"] + text],
                 on=["sentence_idx", "dataset", "perturbation"])
    x = x[x.em < 1].rename(columns={"rr": "recovery_rate", "cr": "contamination_rate"})
    for ds, g in x.groupby("dataset"):
        g = g[text + ["recovery_rate", "contamination_rate", "dep"]].dropna()
        add("Dep-F1 check: rho(SAE cont, Dep-F1)", ds, spearmanr(g.contamination_rate, g.dep)[0])
        pr_, p = spearmanr(rank_residual(g.contamination_rate, g[text]), rank_residual(g.dep, g[text]))
        add("Dep-F1 check: partial rho", ds, pr_)
        add("Dep-F1 check: p", ds, p)
        base = sm.OLS(g.dep, sm.add_constant(g[text])).fit()
        full = sm.OLS(g.dep, sm.add_constant(g[text + ["contamination_rate", "recovery_rate"]])).fit()
        add("Dep-F1 check: dR2", ds, full.rsquared - base.rsquared)
    return pd.DataFrame(rows)


def main():
    a, b = load(SPACED), load(JOINED)
    key = ["dataset", "perturbation", "sentence_idx", "layer"]
    m = a.merge(b, on=key, suffixes=("_s", "_j"))
    if len(m) != len(a) or len(m) != len(b):
        sys.exit(f"row mismatch: spaced {len(a)}, joined {len(b)}, matched {len(m)}")
    other = m[m.perturbation != "partialReverse"]
    for c in ["J_orig_imp", "J_orig_rec", "n_lost", "n_noise"]:
        diff = (other[f"{c}_s"] - other[f"{c}_j"]).abs().max()
        print(f"non-PartialReverse max |diff| {c}: {diff}")
        if diff > 1e-6:
            print("  WARNING: conditions other than PartialReverse changed")
    jr = m[m.perturbation == "partialReverse"]
    print(f"PartialReverse J(O,R) max |diff| (Original and Recovered unchanged): "
          f"{(jr.J_orig_rec_s - jr.J_orig_rec_j).abs().max():.2e}")

    tb = pd.read_csv(SPACED / "text_baselines.csv")
    out = summarize(a, tb).rename(columns={"value": "spaced"}).merge(
        summarize(b, tb).rename(columns={"value": "joined"}), on=["metric", "dataset"])
    out["change"] = out.joined - out.spaced
    out.to_csv(JOINED / "joined_vs_spaced.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
