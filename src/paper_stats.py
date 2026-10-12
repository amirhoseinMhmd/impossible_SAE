"""Condition-level numbers for Table 1 and bootstrap intervals for the rank agreement (W5, W8).

Table 1 reports condition means of the layer-averaged SAE rates, their bigram analogues and
BLEU; the text cites the same means. The rank agreement between the SAE rates and the text
measures is computed over only eight condition means, so we add a percentile bootstrap that
resamples sentences within each condition, recomputes the eight means and the Spearman rho.

Requires $RESULTS_DIR/text_baselines.csv (python src/text_baselines.py).
Run from the repository root:
    RESULTS_DIR=results/N999_mean_joined python src/paper_stats.py
Outputs ($RESULTS_DIR):
    table1_condition_means.csv   means and medians per condition
    rank_agreement_ci.csv        rho over condition means with 95% bootstrap interval
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RESULTS = Path(os.environ.get("RESULTS_DIR", "results/N999_mean_joined"))
B = 2000
SEED = 0
PERT_ORDER = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]
PAIRS = [("recovery_rate", "rec_2"), ("recovery_rate", "bleu_rec"),
         ("contamination_rate", "cont_2"), ("J_orig_rec", "J_RO_2")]
COLS = sorted({c for p in PAIRS for c in p} | {"closer_to_I"})


def main():
    tb = pd.read_csv(RESULTS / "text_baselines.csv")
    keys = ["dataset", "perturbation"]
    g = tb.groupby(keys)[COLS]
    table = pd.concat([g.mean().add_suffix("_mean"), g.median().add_suffix("_median"),
                       tb.groupby(keys).size().rename("n")], axis=1).reset_index()
    table["perturbation"] = pd.Categorical(table.perturbation, PERT_ORDER, ordered=True)
    table = table.sort_values(keys)
    table.to_csv(RESULTS / "table1_condition_means.csv", index=False, float_format="%.3f")

    rng = np.random.default_rng(SEED)
    groups = [sub[COLS].to_numpy() for _, sub in tb.groupby(keys)]
    idx = {c: k for k, c in enumerate(COLS)}

    def rhos(means):
        out = []
        for a, b in PAIRS:
            x, y = means[:, idx[a]], means[:, idx[b]]
            ok = ~(np.isnan(x) | np.isnan(y))
            out.append(spearmanr(x[ok], y[ok])[0])
        return out

    point = rhos(np.array([np.nanmean(v, 0) for v in groups]))
    boot = np.array([rhos(np.array([np.nanmean(v[rng.integers(0, len(v), len(v))], 0) for v in groups]))
                     for _ in range(B)])
    rows = [{"sae": a, "text": b, "rho": point[k],
             "ci_lo": np.nanpercentile(boot[:, k], 2.5), "ci_hi": np.nanpercentile(boot[:, k], 97.5)}
            for k, (a, b) in enumerate(PAIRS)]
    ci = pd.DataFrame(rows)
    ci.to_csv(RESULTS / "rank_agreement_ci.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(table.round(2).to_string(index=False), "\n")
    print(ci.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
