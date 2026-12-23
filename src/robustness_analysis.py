"""Robustness analyses for the SAE recovery metrics (CPU only, reads existing CSVs).

 1. EM=0 conditioning   representational metrics on sentences the recovery model actually
                        changed, so identical recovered text cannot give J(O,R)=1 for free.
 2. Added value         does the SAE metric explain BLEU variation that raw-residual cosine
                        does not (and vice versa), on the EM=0 subset?
 3. Continuous locality per-sentence locality violation (excess distance between originally
                        adjacent words) vs the 4-level perturbation label; mixed models with a
                        random intercept per original sentence.
 4. Null baselines      J(O, swap1 / drop1 / other) per layer, from null_baselines.py
                        (skipped if that CSV does not exist yet).

Usage:  python src/robustness_analysis.py [--run-dir results/N999_mean]
"""
import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
TOKEN = re.compile(r"\w+|[^\w\s]")        # markers fall in the non-word class and are kept
PERT_ORDER = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]


# ----------------------------------------------------------------------------- locality
_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained("gpt2")
    return _TOK


def _pieces(text):
    # perturbations act on GPT-2 tokens, so compare tokens; drop the leading-space marker
    return [t.lstrip("\u0120").lower() for t in _tok().tokenize(text)]


def locality_features(original, impossible):
    """Locality violation of a perturbed sentence, on GPT-2 tokens.

    frac_broken : share of originally adjacent token pairs that are no longer adjacent in
                  the perturbed sequence (information-locality proxy: adjacent tokens carry
                  the most mutual information). Reversed pairs stay adjacent, so this
                  measures distance, not order.
    tau_dist    : normalised inversion count among matched tokens (order change).
    Tokens are matched by identity, k-th occurrence to k-th occurrence (the minimum-
    displacement matching); unmatched tokens (WordHop re-inflections, subword merges after
    shuffling) are skipped. Inserted markers separate neighbours and so count as breaks."""
    o, p = _pieces(original), _pieces(impossible)
    where = {}
    for pos, t in enumerate(p):
        where.setdefault(t, []).append(pos)
    seen, mapped = {}, []
    for t in o:
        k = seen.get(t, 0)
        seen[t] = k + 1
        mapped.append(where[t][k] if t in where and k < len(where[t]) else None)
    pairs = [(a, b) for a, b in zip(mapped, mapped[1:]) if a is not None and b is not None]
    ok = [m for m in mapped if m is not None]
    inv = sum(1 for i in range(len(ok)) for j in range(i + 1, len(ok)) if ok[i] > ok[j])
    npairs = len(ok) * (len(ok) - 1) / 2
    return dict(frac_broken=float(np.mean([abs(b - a) != 1 for a, b in pairs])) if pairs else np.nan,
                tau_dist=inv / npairs if npairs else np.nan,
                match_rate=len(ok) / max(len(o), 1))


# ----------------------------------------------------------------------------- load
def load(run_dir):
    cols = ["sentence_idx", "layer", "dataset", "perturbation", "original", "impossible",
            "orig_wlen", "is_passthrough", "bleu_rec", "em_rec", "recovery_rate",
            "contamination_rate", "J_orig_imp", "J_orig_rec", "cosine_orig_rec",
            "recovered", "bert_f1_rec"]
    df = pd.read_csv(f"{run_dir}/dataset.csv", usecols=cols)
    sent = (df.groupby(["dataset", "perturbation", "sentence_idx"])
              .agg(original=("original", "first"), impossible=("impossible", "first"),
                   orig_wlen=("orig_wlen", "first"), passthrough=("is_passthrough", "first"),
                   bleu=("bleu_rec", "first"), em=("em_rec", "first"),
                   rr=("recovery_rate", "mean"), cr=("contamination_rate", "mean"),
                   j_oi=("J_orig_imp", "mean"), j_or=("J_orig_rec", "mean"),
                   cos_or_sae=("cosine_orig_rec", "mean"),
                   recovered=("recovered", "first"), bert=("bert_f1_rec", "first"))
              .reset_index())
    loc = pd.DataFrame([locality_features(o, i) for o, i in zip(sent.original, sent.impossible)])
    sent = pd.concat([sent, loc], axis=1)
    bow = lambda a, b: len(set(_pieces(a)) & set(_pieces(b))) / max(len(set(_pieces(a)) | set(_pieces(b))), 1)
    sent["bow_j"] = [bow(o, str(r)) for o, r in zip(sent.original, sent.recovered)]  # text-level token-set Jaccard
    sent["log_len"] = np.log(sent["orig_wlen"])
    sent["group"] = sent["dataset"] + "|" + sent["original"].astype(str)
    return df, sent


def sp(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    return stats.spearmanr(a[m], b[m])[0] if m.sum() > 20 else np.nan


# ----------------------------------------------------------------------------- 1. EM=0
def em0_table(sent):
    print("=" * 78)
    print("1. EM=0 CONDITIONING: sentences the recovery model actually changed")
    print("   (WordHop also excludes passthrough). median over sentences; layers averaged")
    print("=" * 78)
    s = sent[(sent.em == 0) & ~sent.passthrough.astype(bool)]
    print(f"{'dataset':11s} {'perturbation':15s} {'n_all':>6s} {'n_EM0':>6s} {'RR':>6s} {'CR':>6s} "
          f"{'J(O,I)':>7s} {'J(O,R)':>7s} {'dJ':>6s} {'BLEU':>6s}")
    for (ds, p), g in s.groupby(["dataset", "perturbation"]):
        n_all = ((sent.dataset == ds) & (sent.perturbation == p)).sum()
        print(f"{ds:11s} {p:15s} {n_all:6d} {len(g):6d} {g.rr.median():6.2f} {g.cr.median():6.2f} "
              f"{g.j_oi.median():7.2f} {g.j_or.median():7.2f} {(g.j_or - g.j_oi).median():+6.2f} "
              f"{g.bleu.median():6.2f}")
    print("\n   Wilcoxon J(O,R) > J(O,I) on EM=0 sentences (does imperfect recovery still help?)")
    for (ds, p), g in s.groupby(["dataset", "perturbation"]):
        if len(g) >= 20:
            pv = stats.wilcoxon(g.j_or, g.j_oi, alternative="greater").pvalue
            print(f"   {ds:11s} {p:15s} n={len(g):4d} p={pv:.1e}")
    return s


# ----------------------------------------------------------------------------- 2. added value
def added_value(df, s, run_dir):
    print("\n" + "=" * 78)
    print("2. ADDED VALUE OVER BLEU / RAW RESIDUAL COSINE (EM=0 sentences, Spearman with BLEU)")
    print("=" * 78)
    raw_path = Path(run_dir) / "raw_cosine_baseline.csv"
    raw = None
    if raw_path.exists():
        raw = (pd.read_csv(raw_path).groupby(["dataset", "perturbation", "sentence_idx"])
                 .agg(cos_or_raw=("cos_OR", "mean")).reset_index())
        s = s.merge(raw, on=["dataset", "perturbation", "sentence_idx"], how="left")
    print(f"{'dataset':11s} {'perturbation':15s} {'n':>5s} {'rho(RR)':>8s} {'rho(J_OR)':>10s} "
          f"{'rho(cosSAE)':>12s} {'rho(cosRaw)':>12s} {'rho(BoW-J)':>11s} {'rho(BERT)':>10s}")
    for (ds, p), g in s.groupby(["dataset", "perturbation"]):
        if len(g) < 30:
            continue
        raw_rho = sp(g.cos_or_raw.values, g.bleu.values) if raw is not None else np.nan
        print(f"{ds:11s} {p:15s} {len(g):5d} {sp(g.rr.values, g.bleu.values):+8.2f} "
              f"{sp(g.j_or.values, g.bleu.values):+10.2f} {sp(g.cos_or_sae.values, g.bleu.values):+12.2f} "
              f"{raw_rho:+12.2f} {sp(g.bow_j.values, g.bleu.values):+11.2f} {sp(g.bert.values, g.bleu.values):+10.2f}")
    # incremental R2 for BLEU: length+perturbation vs + SAE metric vs + raw cosine
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return s
    g = s.dropna(subset=["bleu", "rr", "j_or", "bow_j", "bert"]).copy()
    if raw is not None:
        g = g.dropna(subset=["cos_or_raw"])
    base = "bleu ~ C(perturbation) * C(dataset) + log_len"
    r2 = lambda f: smf.ols(f, g).fit().rsquared
    print(f"\n   OLS R^2 for BLEU (n={len(g)}), cumulative on top of perturbation x dataset + log length:")
    print(f"     base                          {r2(base):.3f}")
    for name, extra in [("+ text token-set Jaccard", "bow_j"), ("+ BERTScore", "bert"),
                        ("+ raw residual cosine", "cos_or_raw" if raw is not None else None),
                        ("+ SAE J(O,R)", "j_or"), ("+ SAE RR + CR", "rr + cr")]:
        if extra:
            print(f"     {name:30s}{r2(base + ' + ' + extra):.3f}")
    text = "bow_j + bert"
    print(f"     text baselines (BoW-J + BERT) {r2(base + ' + ' + text):.3f}")
    print(f"     + SAE J(O,R) on top of text   {r2(base + ' + ' + text + ' + j_or'):.3f}"
          f"   (SAE increment {r2(base + ' + ' + text + ' + j_or') - r2(base + ' + ' + text):+.3f})")
    print(f"     + SAE RR+CR on top of text    {r2(base + ' + ' + text + ' + rr + cr'):.3f}"
          f"   (SAE increment {r2(base + ' + ' + text + ' + rr + cr') - r2(base + ' + ' + text):+.3f})")
    return s


# ----------------------------------------------------------------------------- 3. locality
def locality_models(sent):
    print("\n" + "=" * 78)
    print("3. CONTINUOUS LOCALITY vs 4-LEVEL LABEL (random intercept per original sentence)")
    print("=" * 78)
    s = sent.dropna(subset=["frac_broken", "tau_dist", "rr", "bleu"]).copy()
    print("   median share of adjacent token pairs broken / inversion share, per condition:")
    print(s.groupby(["perturbation", "dataset"])[["frac_broken", "tau_dist"]].median().unstack().reindex(PERT_ORDER).round(2).to_string())
    print(f"   token match rate (median): {s.match_rate.median():.2f}")
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("   statsmodels missing; skipping mixed models")
        return
    s["ladj"] = s["frac_broken"]
    for outcome in ("rr", "bleu"):
        print(f"\n   outcome = {outcome}  (ML fit; compare AIC, lower is better)")
        specs = {
            "label only        ": f"{outcome} ~ C(perturbation) + C(dataset) + log_len",
            "label x dataset   ": f"{outcome} ~ C(perturbation) * C(dataset) + log_len",
            "continuous only   ": f"{outcome} ~ ladj + C(dataset) + log_len",
            "label + continuous": f"{outcome} ~ C(perturbation) + ladj + C(dataset) + log_len",
        }
        res = {}
        for name, f in specs.items():
            m = smf.mixedlm(f, s, groups=s["group"]).fit(reml=False)
            res[name] = m
            print(f"   {name} AIC={m.aic:10.1f}  logL={m.llf:9.1f}")
        m = res["label + continuous"]
        print(f"   in 'label + continuous': frac_broken coef={m.params['ladj']:+.4f} "
              f"(z={m.tvalues['ladj']:+.1f}); log_len coef={m.params['log_len']:+.4f} "
              f"(z={m.tvalues['log_len']:+.1f})")
    print("\n   within-condition Spearman(frac_broken, outcome), length partialled out:")
    for (ds, p), g in s.groupby(["dataset", "perturbation"]):
        if len(g) < 40 or g.frac_broken.nunique() < 5:
            continue
        resid = lambda y: y - np.polyval(np.polyfit(g.log_len, y, 1), g.log_len)
        r_rr = stats.spearmanr(resid(g.frac_broken), resid(g.rr))[0]
        r_b = stats.spearmanr(resid(g.frac_broken), resid(g.bleu))[0]
        print(f"   {ds:11s} {p:15s} n={len(g):4d} rho(RR)={r_rr:+.2f} rho(BLEU)={r_b:+.2f}")


# ----------------------------------------------------------------------------- 4. nulls
def null_table(df, run_dir):
    path = Path(run_dir) / "null_baselines.csv"
    print("\n" + "=" * 78)
    print("4. NULL BASELINES: median J(O, .) by layer")
    print("=" * 78)
    if not path.exists():
        print("   (no null_baselines.csv yet; run src/null_baselines.py on a GPU node)")
        return
    nb = pd.read_csv(path)
    real = (df.groupby(["dataset", "perturbation", "layer"])["J_orig_imp"].median().rename("J").reset_index())
    for ds in sorted(nb.dataset.unique()):
        print(f"\n   {ds}")
        tab = nb[nb.dataset == ds].groupby(["control", "layer"])["J_orig_ctrl"].median().unstack().round(2)
        for p in PERT_ORDER:
            r = real[(real.dataset == ds) & (real.perturbation == p)].set_index("layer")["J"].round(2)
            tab.loc[f"[{p}]"] = r
        print(tab.to_string())
        floor = nb[(nb.dataset == ds) & (nb.control == "other")].groupby("layer")["J_orig_ctrl"].median()
        sw = nb[(nb.dataset == ds) & (nb.control == "swap1")].groupby("layer")["J_orig_ctrl"].median()
        print("   floor-normalised J = (J - J_other)/(1 - J_other) at layers 0, 6, 11:")
        for p in PERT_ORDER:
            r = real[(real.dataset == ds) & (real.perturbation == p)].set_index("layer")["J"]
            norm = ((r - floor) / (1 - floor)).round(2)
            print(f"     {p:15s} " + "  ".join(f"L{L}={norm.get(L, np.nan):+.2f}" for L in (0, 6, 11)))
        print(f"     {'swap1 (1 edit)':15s} " + "  ".join(
            f"L{L}={((sw.get(L, np.nan) - floor.get(L, np.nan)) / (1 - floor.get(L, np.nan))):+.2f}" for L in (0, 6, 11)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="results/N999_mean")
    a = ap.parse_args()
    df, sent = load(a.run_dir)
    s = em0_table(sent)
    added_value(df, s, a.run_dir)
    locality_models(sent)
    null_table(df, a.run_dir)


if __name__ == "__main__":
    main()
