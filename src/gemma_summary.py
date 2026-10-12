"""Summaries of the Gemma-2-2B / Gemma Scope observer run (src/gemma_observer.py).

For each core claim of the paper, the same quantity for the second observer:
  rates      condition means of layer-averaged recovery / contamination, with the unrelated-
             sentence chance level and the one-swap reference (RQ1, check 1)
  ranking    Spearman rho of the rates with their bigram analogues over the eight condition
             means, and within conditions (RQ1, check 2)
  depth      J(O,.) per layer rescaled between the unrelated-sentence level and 1, for the
             Perturbed text and the one-swap edit, and the locality ordering per layer (RQ2, check 3)
  tokens     PartialReverse read as space-separated vs joined text (check 4)
  raw        within-condition rho with BLEU of J(O,R) and of raw / centered / standardized residual
             cosine pooled over the same positions (check 2)
  depf1      partial correlation of contamination with Dep-F1 after the five text measures

Run from the repository root:
    RESULTS_DIR=results/N999_mean_joined python src/gemma_summary.py
Outputs: $RESULTS_DIR/gemma_summary_*.csv and figures/gemma_rescaled.png
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
RESULTS = Path(os.environ.get("RESULTS_DIR", "results/N999_mean_joined"))
PERT = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]
KEYS = ["dataset", "perturbation"]


def load():
    g = pd.read_csv(RESULTS / "gemma_observer.csv")
    ds = (pd.read_csv(RESULTS / "dataset.csv", usecols=["sentence_idx", "is_passthrough", "bleu_rec"])
            .drop_duplicates("sentence_idx"))
    g = g.merge(ds, on="sentence_idx", how="left")
    return g[~((g.perturbation == "wordHop") & (g.is_passthrough == 1))]


def rates_table(sent):
    t = sent.groupby(KEYS)[["rec_R", "cont_R", "rec_U", "cont_U", "rec_S", "cont_S"]].mean()
    med = sent.groupby(KEYS)[["rec_R", "rec_U"]].median().add_suffix("_median")
    diff = (sent.rec_R - sent.rec_U).groupby([sent.dataset, sent.perturbation]).median().rename("rec_R_minus_U_median")
    return pd.concat([t, med, diff, sent.groupby(KEYS).size().rename("n")], axis=1).reset_index()


def ranking(sent):
    tb = pd.read_csv(RESULTS / "text_baselines.csv")[KEYS + ["sentence_idx", "rec_2", "cont_2", "bleu_rec"]]
    m = sent.drop(columns=["bleu_rec"]).merge(tb, on=KEYS + ["sentence_idx"])
    cm = m.groupby(KEYS)[["rec_R", "cont_R", "rec_2", "cont_2", "bleu_rec"]].mean()
    rows = [{"level": "across conditions (means)", "condition": "all", "pair": f"{a}~{b}",
             "rho": spearmanr(cm[a], cm[b])[0]}
            for a, b in [("rec_R", "rec_2"), ("cont_R", "cont_2"), ("rec_R", "bleu_rec")]]
    for (d, p), s in m.groupby(KEYS):
        s = s[["rec_R", "rec_2"]].dropna()
        rows.append({"level": "within", "condition": f"{d}/{p}", "pair": "rec_R~rec_2",
                     "rho": spearmanr(s.rec_R, s.rec_2)[0]})
    return pd.DataFrame(rows), m


def depth(g):
    lay = g.groupby(["dataset", "perturbation", "layer"])[["J_OI", "J_OR", "J_OS", "J_OU", "J_OIs"]].mean().reset_index()
    j0 = g.groupby(["dataset", "layer"]).J_OU.mean().rename("J0")
    lay = lay.join(j0, on=["dataset", "layer"])
    for c in ["J_OI", "J_OR", "J_OS", "J_OIs"]:
        lay[f"{c}_resc"] = (lay[c] - lay.J0) / (1 - lay.J0)
    order = {}
    for col in ["J_OI", "J_OI_spacedPR"]:
        ok = 0
        tot = 0
        for (d, L), s in lay.groupby(["dataset", "layer"]):
            v = s.set_index("perturbation").J_OI.copy()
            if col == "J_OI_spacedPR":
                v["partialReverse"] = s.set_index("perturbation").loc["partialReverse", "J_OIs"]
            vals = [v[p] for p in PERT]
            ok += all(vals[i] > vals[i + 1] for i in range(3))
            tot += 1
        order[col] = (ok, tot)
    return lay, order


def raw(sent, B=1000):
    """rho with BLEU of J(O,R) and the raw measures, and a paired bootstrap of J(O,R) minus the
    best raw measure (chosen per condition, which favours the raw baseline)."""
    rng = np.random.default_rng(0)
    cols = ["J_OR", "raw_OR", "rawc_OR", "rawz_OR"]
    rows = []
    for (d, p), s in sent.groupby(KEYS):
        s = s[cols + ["bleu_rec"]].dropna()
        row = {"dataset": d, "perturbation": p, "n": len(s),
               **{f"rho_{c}": spearmanr(s[c], s.bleu_rec)[0] for c in cols}}
        best = max(cols[1:], key=lambda c: row[f"rho_{c}"])
        a = s[["J_OR", best, "bleu_rec"]].to_numpy()
        diffs = []
        for _ in range(B):
            x = a[rng.integers(0, len(a), len(a))]
            diffs.append(spearmanr(x[:, 0], x[:, 2])[0] - spearmanr(x[:, 1], x[:, 2])[0])
        row.update({"best_raw": best, "diff": row["rho_J_OR"] - row[f"rho_{best}"],
                    "ci_lo": np.percentile(diffs, 2.5), "ci_hi": np.percentile(diffs, 97.5)})
        rows.append(row)
    return pd.DataFrame(rows)


def depf1(m):
    from contamination_validity import rank_residual
    from sacrebleu.metrics import CHRF
    ds = (pd.read_csv(RESULTS / "dataset.csv", usecols=["sentence_idx", "dep_f1_rec", "ppl_rec", "em_rec",
                                                         "original", "recovered"])
            .drop_duplicates("sentence_idx"))
    m = m.merge(ds, on="sentence_idx")
    m = m[(m.perturbation != "wordHop") & (m.em_rec < 1)].copy()
    chrf = CHRF()
    m["chrf"] = [chrf.sentence_score(str(r), [str(o)]).score / 100 for o, r in zip(m.original, m.recovered)]
    m["surprisal"] = np.log(m.ppl_rec)
    ctrl = ["rec_2", "cont_2", "bleu_rec", "chrf", "surprisal"]
    rows = []
    for (d, p), s in m.groupby(KEYS):
        s = s[ctrl + ["cont_R", "dep_f1_rec"]].dropna()
        pr, pv = spearmanr(rank_residual(s.cont_R, s[ctrl]), rank_residual(s.dep_f1_rec, s[ctrl]))
        rows.append({"dataset": d, "perturbation": p, "n": len(s),
                     "rho_cont_dep": spearmanr(s.cont_R, s.dep_f1_rec)[0], "partial_rho": pr, "p": pv})
    return pd.DataFrame(rows)


def figure(lay):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(zip(PERT, ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    for c, (dname, title) in enumerate([("bnc_spoken", "bnc_spoken"), ("gutenberg", "Gutenberg")]):
        s = lay[lay.dataset == dname]
        for r, (col, lab) in enumerate([("J_OI_resc", "Perturbed"), ("J_OR_resc", "Recovered")]):
            ax = axes[r, c]
            for p in PERT:
                q = s[s.perturbation == p]
                ax.plot(q.layer, q[col], marker="o", ms=3, color=colors[p], label=p)
            sw = s.groupby("layer").J_OS_resc.mean()
            ax.plot(sw.index, sw.values, "k--", label="one swap")
            ax.set_title(f"{title}: {lab}")
            ax.set_ylim(-0.05, 1.02)
            ax.grid(alpha=0.3)
            if r == 1:
                ax.set_xlabel("layer (Gemma-2-2B, resid_post)")
            if c == 0:
                ax.set_ylabel("rescaled J(O, .)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    out = RESULTS / "figures" / "gemma_rescaled.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200)
    print("figure ->", out)


def main():
    pd.set_option("display.width", 220, "display.max_columns", 40)
    g = load()
    num = [c for c in g.columns if c not in KEYS + ["sentence_idx", "layer"]]
    sent = g.groupby(KEYS + ["sentence_idx"])[num].mean().reset_index()

    rt = rates_table(sent); rt.to_csv(RESULTS / "gemma_summary_rates.csv", index=False, float_format="%.3f")
    rk, m = ranking(sent); rk.to_csv(RESULTS / "gemma_summary_ranking.csv", index=False, float_format="%.3f")
    lay, order = depth(g); lay.to_csv(RESULTS / "gemma_summary_depth.csv", index=False, float_format="%.3f")
    rw = raw(sent); rw.to_csv(RESULTS / "gemma_summary_raw.csv", index=False, float_format="%.3f")
    dp = depf1(m); dp.to_csv(RESULTS / "gemma_summary_depf1.csv", index=False, float_format="%.3f")

    print("== rates (means, layer-averaged) ==\n", rt.round(2).to_string(index=False))
    print("\n== ranking ==\n", rk.round(2).to_string(index=False))
    print("\n== locality ordering of J(O,I) holds at (pairs, total):", order)
    first, last = lay.layer.min(), lay.layer.max()
    print("\n== rescaled J, first vs last layer ==")
    print(lay[lay.layer.isin([first, last])].pivot_table(index=["dataset", "perturbation"], columns="layer",
          values=["J_OI_resc", "J_OS_resc", "J_OIs"]).round(2).to_string())
    print("\n== raw vs SAE (rho with BLEU) ==\n", rw.round(2).to_string(index=False))
    print("\n== contamination vs Dep-F1 ==\n", dp.round(3).to_string(index=False))
    mk = pd.read_csv(RESULTS / "gemma_marker_check.csv")
    mk = mk[mk.n_markers > 0]
    print("\nshare of perturbed texts with every marker masked:",
          ((mk.n_masked > 0) & (mk.n_masked % mk.n_markers == 0)).groupby(mk.perturbation).mean().round(3).to_dict())
    figure(lay)


if __name__ == "__main__":
    main()
