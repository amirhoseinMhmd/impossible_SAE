"""Held-out check of the within-condition SAE signal (contamination -> Dep-F1).

contamination_validity.py shows that SAE contamination keeps a partial correlation with the
Dep-F1 of non-exact outputs after controlling for text measures, but a partial correlation
is an in-sample statement. Here we ask whether adding SAE contamination improves prediction
of Dep-F1 on unseen sentences. Within each reordering condition, on the same outputs as
dep_f1_check_v2, we fit two linear models with identical repeated K-fold splits:

  baseline      Dep-F1 ~ bigram recovery + bigram contamination + BLEU + chrF + surprisal
  + SAE cont.   baseline + SAE contamination rate
  + shuffled    baseline + SAE contamination rate permuted across sentences (null control:
                a useless extra predictor should not help on held-out data)

and report the held-out R^2 and MAE of each, plus the paired difference per repeat
(+ SAE minus baseline; a positive dR^2 and negative dMAE favour the SAE term) with a
bootstrap interval over sentences.

Requires results/N999_mean/text_baselines.csv and the dataset csv (as contamination_validity.py).
Output: results/N999_mean/heldout_depf1.csv
Run from the repository root:  python src/heldout_depf1.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RepeatedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_baselines import RESULTS, DATASET_CSV

SEED = 0
K, REPEATS, BOOT = 10, 5, 2000
TEXT = ["rec_2", "cont_2", "bleu_rec", "chrf", "surprisal"]


def load() -> pd.DataFrame:
    tb = pd.read_csv(RESULTS / "text_baselines.csv")
    cols = ["sentence_idx", "dataset", "perturbation", "dep_f1_rec", "ppl_rec", "original", "recovered"]
    ds = (pd.read_csv(DATASET_CSV, usecols=cols)
            .drop_duplicates(["sentence_idx", "dataset", "perturbation"]))
    df = tb.merge(ds, on=["sentence_idx", "dataset", "perturbation"])
    df = df[(df.perturbation != "wordHop") & (df.em_rec < 1)].copy()
    chrf = CHRF()
    df["chrf"] = [chrf.sentence_score(str(r), [str(o)]).score / 100
                  for o, r in zip(df.original, df.recovered)]
    df["surprisal"] = np.log(df.ppl_rec)
    return df


def cv_predictions(X: np.ndarray, y: np.ndarray, splits) -> np.ndarray:
    """Out-of-fold predictions, shape (repeats, n)."""
    pred = np.zeros((REPEATS, len(y)))
    for k, (tr, te) in enumerate(splits):
        pred[k // K, te] = LinearRegression().fit(X[tr], y[tr]).predict(X[te])
    return pred


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    rng = np.random.default_rng(SEED)
    df = load()
    rows = []
    for (d, pt), g in df.groupby(["dataset", "perturbation"]):
        g = g[TEXT + ["contamination_rate", "dep_f1_rec"]].dropna().reset_index(drop=True)
        if len(g) < 30:
            continue
        y = g.dep_f1_rec.to_numpy()
        Xb = g[TEXT].to_numpy()
        Xs = g[TEXT + ["contamination_rate"]].to_numpy()
        shuf = g.contamination_rate.to_numpy().copy()
        rng.shuffle(shuf)
        Xn = np.column_stack([Xb, shuf])
        splits = list(RepeatedKFold(n_splits=K, n_repeats=REPEATS, random_state=SEED).split(Xb))
        P = {name: cv_predictions(X, y, splits) for name, X in
             [("base", Xb), ("sae", Xs), ("shuf", Xn)]}
        # per-repeat scores, then mean over repeats
        sc = {n: (np.mean([r2(y, p[r]) for r in range(REPEATS)]),
                  np.mean([np.abs(y - p[r]).mean() for r in range(REPEATS)])) for n, p in P.items()}
        # bootstrap over sentences of the paired difference (repeat-averaged predictions)
        pb, ps = P["base"].mean(0), P["sae"].mean(0)
        d_r2, d_mae = [], []
        for _ in range(BOOT):
            i = rng.integers(0, len(y), len(y))
            d_r2.append(r2(y[i], ps[i]) - r2(y[i], pb[i]))
            d_mae.append(np.abs(y[i] - ps[i]).mean() - np.abs(y[i] - pb[i]).mean())
        lo, hi = np.percentile(d_r2, [2.5, 97.5])
        mlo, mhi = np.percentile(d_mae, [2.5, 97.5])
        rows.append({"dataset": d, "perturbation": pt, "n": len(y),
                     "R2_base": sc["base"][0], "R2_sae": sc["sae"][0], "R2_shuffled": sc["shuf"][0],
                     "dR2": sc["sae"][0] - sc["base"][0], "dR2_lo": lo, "dR2_hi": hi,
                     "MAE_base": sc["base"][1], "MAE_sae": sc["sae"][1], "MAE_shuffled": sc["shuf"][1],
                     "dMAE": sc["sae"][1] - sc["base"][1], "dMAE_lo": mlo, "dMAE_hi": mhi})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "heldout_depf1.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
