"""Is the recovery rate saturated, or driven by a few frequent features? (reviewer point W2)

The concern: Gutenberg PartialReverse has median recovery 1.00 although EM is 0.52, and
Experiment 4 says its lost features are mostly punctuation. If |Lost| is small and made of a
few ubiquitous features (e.g. sentence-final period), restoring the period alone gives
recovery 1.0.

Part A (needs only dataset.csv, runs anywhere):
  recovery_saturation_lost_dist.csv   |Lost| and |Noise| per condition: quantiles, share of
                                      sentences with |Lost| <= 5 / <= 10, share at recovery 1.0;
                                      layer-averaged recovery overall and on outputs that are
                                      not an exact match (EM = 0)
  recovery_saturation_by_lost.csv     median recovery per |Lost| bin per condition

Part B (needs results/N999_mean/features/L*.npz, i.e. the cluster):
  For every layer, the document frequency df_f of each feature = share of a dataset's unique
  Original sentences in which it is active. Recovery and contamination are recomputed as
    standard        the paper's rate (check: must match dataset.csv)
    idf             each feature weighted by log(1/df_f), so ubiquitous features count little
    excl_df>=0.5    features active in >= 50% of Originals removed
    excl_df>=0.2    features active in >= 20% of Originals removed
    excl_top10      the condition's 10 most frequently lost (noise) features removed
    excl_top50      same with 50
  Rates are NaN when the remaining Lost (Noise) set is empty; `n_valid` counts sentences left.
  Outputs:
  recovery_saturation_variants.csv       per sentence and layer, all variants
  recovery_saturation_summary.csv        per condition, layer-averaged medians + n_valid
  recovery_saturation_concentration.csv  per condition and layer: share of all lost
                                         (sentence, feature) instances covered by the top
                                         1/10/50 features, and the df of the top features

Usage (repository root):
  python src/recovery_saturation.py                  # part A, and part B if features exist
  python src/recovery_saturation.py --run-dir DIR --layers 0,6,11
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, THRESHOLD_VALUE

PERT_ORDER = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]
KEYS = ["dataset", "perturbation"]
DF_CUTS = (0.5, 0.2)
TOPKS = (10, 50)


def order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["perturbation"] = pd.Categorical(df.perturbation, PERT_ORDER, ordered=True)
    return df.sort_values(KEYS + [c for c in ("layer",) if c in df.columns])


# ---------------------------------------------------------------- part A
def lost_distribution(run_dir: Path) -> None:
    df = pd.read_csv(run_dir / "dataset.csv")
    # WordHop analysed on sentences the perturbation changes, as in the paper
    df = df[~((df.perturbation == "wordHop") & (df.is_passthrough.astype(bool)))]

    rows = []
    for key, s in df.groupby(KEYS):
        has = s[s.n_lost > 0]
        rows.append({
            "dataset": key[0], "perturbation": key[1],
            "n_rows": len(s),
            "lost_q10": s.n_lost.quantile(.1), "lost_median": s.n_lost.median(),
            "lost_q90": s.n_lost.quantile(.9),
            "noise_median": s.n_noise.median(),
            "active_orig_median": s.n_active_orig.median(),
            "share_lost_0": (s.n_lost == 0).mean(),
            "share_lost_le5": (s.n_lost <= 5).mean(),
            "share_lost_le10": (s.n_lost <= 10).mean(),
            "share_rec_1": (has.recovery_rate == 1).mean(),
            "rec_median": has.recovery_rate.median(),
            "rec_median_lost_gt10": has[has.n_lost > 10].recovery_rate.median(),
            "share_rec_1_lost_gt10": (has[has.n_lost > 10].recovery_rate == 1).mean(),
        })
    dist = pd.DataFrame(rows)

    # layer-averaged per sentence (as in the paper), split by exact match of the output
    sent = (df.groupby(["sentence_idx"] + KEYS)
              .agg(rec=("recovery_rate", "mean"), em=("em_rec", "first")).reset_index())
    em_rows = []
    for key, s in sent.groupby(KEYS):
        ne = s[s.em == 0]
        em_rows.append({"dataset": key[0], "perturbation": key[1],
                        "share_em1": (s.em == 1).mean(),
                        "rec_sent_median": s.rec.median(), "rec_sent_mean": s.rec.mean(),
                        "rec_sent_median_em0": ne.rec.median(),
                        "rec_sent_mean_em0": ne.rec.mean(),
                        "share_rec_ge0.99_em0": (ne.rec >= 0.99).mean()})
    dist = dist.merge(pd.DataFrame(em_rows), on=KEYS)
    order(dist).to_csv(run_dir / "recovery_saturation_lost_dist.csv",
                       index=False, float_format="%.3f")

    bins = [0, 2, 5, 10, 20, 50, np.inf]
    labels = ["1-2", "3-5", "6-10", "11-20", "21-50", ">50"]
    has = df[df.n_lost > 0].copy()
    has["lost_bin"] = pd.cut(has.n_lost, bins=bins, labels=labels)
    by = (has.groupby(KEYS + ["lost_bin"], observed=True)
             .agg(n=("recovery_rate", "size"), rec_median=("recovery_rate", "median"),
                  share_rec_1=("recovery_rate", lambda x: (x == 1).mean()))
             .reset_index())
    order(by).to_csv(run_dir / "recovery_saturation_by_lost.csv", index=False,
                     float_format="%.3f")
    print("Part A written: recovery_saturation_lost_dist.csv, recovery_saturation_by_lost.csv")


# ---------------------------------------------------------------- part B
def stack_to_2d(arr: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(x) for x in arr]) if arr.dtype == object else arr


def weighted_rate(hit: np.ndarray, base: np.ndarray, w: np.ndarray) -> np.ndarray:
    num = (hit * w).sum(1)
    den = (base * w).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def variants_for_layer(surface: pd.DataFrame, F_o, F_i, F_r, layer: int, thr: float):
    B_o, B_i, B_r = F_o > thr, F_i > thr, F_r > thr
    lost, noise = B_o & ~B_i, B_i & ~B_o
    out = pd.DataFrame({"sentence_idx": surface.sentence_idx.values, "layer": layer,
                        "dataset": surface.dataset.values,
                        "perturbation": surface.perturbation.values,
                        "n_lost": lost.sum(1), "n_noise": noise.sum(1)})
    conc_rows = []
    for col in [f"{m}_{v}" for m in ("rec", "cont") for v in
                ["standard", "idf"] + [f"excl_df{c}" for c in DF_CUTS] +
                [f"excl_top{k}" for k in TOPKS]]:
        out[col] = np.nan

    for ds, ds_rows in surface.groupby("dataset").groups.items():
        ds_rows = np.asarray(ds_rows)
        # document frequency over the dataset's unique Original sentences
        uniq = surface.loc[ds_rows].drop_duplicates("original").index.values
        dfreq = B_o[uniq].mean(0)
        idf = np.log(1.0 / np.clip(dfreq, 1.0 / len(uniq), 1.0))  # never-active -> max weight

        for pt in surface.loc[ds_rows].perturbation.unique():
            r = ds_rows[surface.loc[ds_rows].perturbation.values == pt]
            L, N, R = lost[r], noise[r], B_r[r]
            ones = np.ones(L.shape[1])
            weights = {"standard": ones, "idf": idf}
            for c in DF_CUTS:
                weights[f"excl_df{c}"] = (dfreq < c).astype(float)
            lost_count, noise_count = L.sum(0), N.sum(0)
            for k in TOPKS:
                w_l = ones.copy(); w_l[np.argsort(-lost_count)[:k]] = 0
                w_n = ones.copy(); w_n[np.argsort(-noise_count)[:k]] = 0
                weights[f"excl_top{k}"] = (w_l, w_n)
            for name, w in weights.items():
                w_l, w_n = w if isinstance(w, tuple) else (w, w)
                out.loc[r, f"rec_{name}"] = weighted_rate(L & R, L, w_l)
                out.loc[r, f"cont_{name}"] = weighted_rate(N & R, N, w_n)

            total = lost_count.sum()
            top = np.argsort(-lost_count)
            conc_rows.append({
                "dataset": ds, "perturbation": pt, "layer": layer,
                "lost_instances": int(total),
                "distinct_lost_features": int((lost_count > 0).sum()),
                **{f"share_top{k}": lost_count[top[:k]].sum() / max(total, 1)
                   for k in (1, 10, 50)},
                "top1_lost_freq": lost_count[top[0]] / len(r),
                "top10_median_df": float(np.median(dfreq[top[:10]])),
                "share_lost_with_df_ge0.5": (L * (dfreq >= 0.5)).sum() / max(total, 1),
            })
    return out, conc_rows


def feature_variants(run_dir: Path, layers: list[int], thr: float) -> None:
    feat_dir = run_dir / "features"
    surface = pd.read_csv(run_dir / "surface.csv").reset_index(drop=True)
    surface.insert(0, "sentence_idx", surface.index)
    frames, conc = [], []
    for layer in layers:
        path = feat_dir / f"L{layer}.npz"
        if not path.exists():
            print(f"  [skip] {path} not found")
            continue
        data = np.load(path, allow_pickle=True)
        F_o, F_i, F_r = (stack_to_2d(data[k]) for k in ("orig", "imp", "rec"))
        assert F_o.shape[0] == len(surface), f"L{layer}: row count mismatch"
        print(f"  L{layer}: {F_o.shape}")
        v, c = variants_for_layer(surface, F_o, F_i, F_r, layer, thr)
        frames.append(v)
        conc += c
        del data, F_o, F_i, F_r
    if not frames:
        print("Part B skipped: no feature files (run on the cluster).")
        return

    var = pd.concat(frames, ignore_index=True)
    var = var.merge(surface[["sentence_idx", "original", "impossible"]], on="sentence_idx")
    var = var[~((var.perturbation == "wordHop") & (var.original == var.impossible))]
    var = var.drop(columns=["original", "impossible"])

    # check: the standard variant must reproduce dataset.csv
    ds_path = run_dir / "dataset.csv"
    if ds_path.exists():
        ref = pd.read_csv(ds_path, usecols=["sentence_idx", "layer", "recovery_rate",
                                            "contamination_rate"])
        chk = var.merge(ref, on=["sentence_idx", "layer"])
        for a, b in (("rec_standard", "recovery_rate"), ("cont_standard", "contamination_rate")):
            diff = np.nanmax(np.abs(chk[a] - chk[b]))
            print(f"  check {a} vs dataset.csv {b}: max |diff| = {diff:.2e}")

    var.to_csv(run_dir / "recovery_saturation_variants.csv", index=False, float_format="%.4f")
    order(pd.DataFrame(conc)).to_csv(run_dir / "recovery_saturation_concentration.csv",
                                     index=False, float_format="%.3f")

    rate_cols = [c for c in var.columns if c.startswith(("rec_", "cont_"))]
    per_sent = var.groupby(["sentence_idx"] + KEYS)[rate_cols].mean().reset_index()
    g = per_sent.groupby(KEYS)
    summary = pd.concat(
        [g[rate_cols].median().add_suffix("_median"),
         g[[c for c in rate_cols if c.startswith("rec_")]]
           .agg(lambda x: (x == 1).mean()).add_suffix("_share1"),
         g[rate_cols].count().add_suffix("_n_valid")], axis=1).reset_index()
    order(summary).to_csv(run_dir / "recovery_saturation_summary.csv", index=False,
                          float_format="%.3f")
    print("Part B written: recovery_saturation_{variants,summary,concentration}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=RESULTS_DIR)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--threshold", type=float, default=THRESHOLD_VALUE)
    ap.add_argument("--skip-features", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    layers = list(range(12)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]

    if (run_dir / "dataset.csv").exists():
        lost_distribution(run_dir)
    if not args.skip_features:
        feature_variants(run_dir, layers, args.threshold)


if __name__ == "__main__":
    main()
