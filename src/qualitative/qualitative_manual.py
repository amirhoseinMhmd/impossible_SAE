"""
qualitative_manual.py — select top lost/recovered SAE features and append them
to human_annotations.csv for manual description and categorization.

Already-annotated features (matched by dataset|perturbation|layer|feature_index)
are never overwritten or duplicated. Only new features are appended, with blank
description and category columns for you to fill in.

Layer-group mode (default):
  Groups layers into early (0-2), middle (3-7), late (8-11). For each group the
  per-feature frequency is taken as the max across layers in that group.

Single-layer mode (--layer N):
  Uses a single layer directly.

Usage (from repo root):
    python src/qualitative/qualitative_manual.py --dataset bnc_spoken --perturbation fullShuffle
    python src/qualitative/qualitative_manual.py --perturbation partialReverse localShuffle
    python src/qualitative/qualitative_manual.py --layer 9 --set RECOVERED
    python src/qualitative/qualitative_manual.py --top-n 20 --min-freq-lost 0.4
"""

import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ACTIVE_MODE, N_SAMPLES, POOLING, THRESHOLD_VALUE, TOPK

_HERE     = Path(__file__).resolve().parent
_ROOT     = _HERE.parent.parent
ANNOT     = _ROOT / "data" / "human_annotations.csv"
NP_URL    = "https://www.neuronpedia.org/gpt2-small/{layer}-res-jb/{feature_id}"
N_LAYERS  = 12

LAYER_GROUPS = {
    "early":  list(range(0, 3)),
    "middle": list(range(3, 8)),
    "late":   list(range(8, 12)),
}

# reverse map: layer → group name
LAYER_TO_GROUP = {l: g for g, ls in LAYER_GROUPS.items() for l in ls}


# ── feature activation helpers ────────────────────────────────────────────────

def to_active(F: np.ndarray) -> np.ndarray:
    if ACTIVE_MODE == "threshold":
        return F > THRESHOLD_VALUE
    if ACTIVE_MODE == "topk":
        idx = np.argpartition(-F, kth=TOPK, axis=1)[:, :TOPK]
        B = np.zeros_like(F, dtype=bool)
        np.put_along_axis(B, idx, True, axis=1)
        return B
    raise ValueError(f"Unknown ACTIVE_MODE: {ACTIVE_MODE}")


def load_features(run_dir: Path, layer: int, row_idx: np.ndarray):
    """Load orig/imp/rec activations for a layer and subset of rows."""
    path = run_dir / "features" / f"L{layer}.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    def _s(a): return np.stack([np.asarray(x) for x in a]) if a.dtype == object else a
    return _s(data["orig"])[row_idx], _s(data["imp"])[row_idx], _s(data["rec"])[row_idx]


def freq_lost_rec(F_o, F_i, F_r):
    """Return (freq_lost, freq_recovered) arrays over features."""
    B_o, B_i, B_r = to_active(F_o), to_active(F_i), to_active(F_r)
    lost      = B_o & ~B_i
    recovered = lost & B_r
    return lost.mean(axis=0), recovered.mean(axis=0)


def top_features(freq: np.ndarray, min_freq: float, top_n: int):
    above = np.where(freq >= min_freq)[0]
    if not len(above):
        return np.array([], dtype=int), np.array([], dtype=float)
    s = above[np.argsort(-freq[above])]
    return s[:top_n], freq[s[:top_n]]


# ── row builders ──────────────────────────────────────────────────────────────

def rows_for_layer(dataset, perturbation, layer, run_dir, surface_df,
                   min_freq_lost, min_freq_rec, top_n, sets):
    mask = (surface_df["dataset"] == dataset) & (surface_df["perturbation"] == perturbation)
    idx  = np.where(mask.values)[0]
    if not len(idx):
        return []

    res = load_features(run_dir, layer, idx)
    if res is None:
        print(f"  [skip] L{layer} not found")
        return []

    fl, fr = freq_lost_rec(*res)
    layer_group = LAYER_TO_GROUP.get(layer, str(layer))
    out = []

    if "LOST" in sets:
        for fid, freq in zip(*top_features(fl, min_freq_lost, top_n)):
            out.append(_row(dataset, perturbation, layer, layer_group, int(fid), "LOST"))
    if "RECOVERED" in sets:
        for fid, freq in zip(*top_features(fr, min_freq_rec, top_n)):
            out.append(_row(dataset, perturbation, layer, layer_group, int(fid), "RECOVERED"))

    print(f"  {dataset}/{perturbation} L{layer}: "
          f"{sum(1 for r in out if r['set']=='LOST')} LOST, "
          f"{sum(1 for r in out if r['set']=='RECOVERED')} RECOVERED")
    return out


def rows_for_group(dataset, perturbation, group_name, layers, run_dir, surface_df,
                   min_freq_lost, min_freq_rec, top_n, sets):
    mask = (surface_df["dataset"] == dataset) & (surface_df["perturbation"] == perturbation)
    idx  = np.where(mask.values)[0]
    if not len(idx):
        return []

    fl_max = fr_max = None
    peak_l = peak_r = None

    for layer in layers:
        res = load_features(run_dir, layer, idx)
        if res is None:
            continue
        fl, fr = freq_lost_rec(*res)
        if fl_max is None:
            fl_max, fr_max = fl.copy(), fr.copy()
            peak_l = np.full_like(fl, layer, dtype=int)
            peak_r = np.full_like(fr, layer, dtype=int)
        else:
            better_l = fl > fl_max;  peak_l[better_l] = layer;  np.maximum(fl_max, fl, out=fl_max)
            better_r = fr > fr_max;  peak_r[better_r] = layer;  np.maximum(fr_max, fr, out=fr_max)

    if fl_max is None:
        return []

    out = []
    if "LOST" in sets:
        for fid, freq in zip(*top_features(fl_max, min_freq_lost, top_n)):
            out.append(_row(dataset, perturbation, int(peak_l[fid]), group_name, int(fid), "LOST"))
    if "RECOVERED" in sets:
        for fid, freq in zip(*top_features(fr_max, min_freq_rec, top_n)):
            out.append(_row(dataset, perturbation, int(peak_r[fid]), group_name, int(fid), "RECOVERED"))

    print(f"  {dataset}/{perturbation} [{group_name}]: "
          f"{sum(1 for r in out if r['set']=='LOST')} LOST, "
          f"{sum(1 for r in out if r['set']=='RECOVERED')} RECOVERED")
    return out


def _row(dataset, perturbation, layer, layer_group, feature_index, set_name):
    return {
        "dataset":        dataset,
        "perturbation":   perturbation,
        "layer":          layer,
        "feature_index":  feature_index,
        "layer_group":    layer_group,
        "set":            set_name,
        "neuronpedia_url": NP_URL.format(layer=layer, feature_id=feature_index),
        "description":    "",
        "category":       "",
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",      default="bnc_spoken",
                        help="Dataset(s): gutenberg, bnc_spoken, or both (default: bnc_spoken)")
    parser.add_argument("--perturbation", nargs="+", default=["partialReverse", "localShuffle"],
                        help="Perturbation name(s) (default: partialReverse localShuffle)")
    parser.add_argument("--set",          nargs="+", default=["LOST"],
                        choices=["LOST", "RECOVERED"],
                        help="Which sets to include (default: LOST)")
    parser.add_argument("--layer",        type=int, default=None,
                        help="Use a single layer instead of layer groups")
    parser.add_argument("--top-n",        type=int, default=10)
    parser.add_argument("--min-freq-lost",type=float, default=0.40)
    parser.add_argument("--min-freq-rec", type=float, default=0.30)
    parser.add_argument("--n",            type=int, default=N_SAMPLES)
    parser.add_argument("--pooling",      type=str, default=POOLING)
    args = parser.parse_args()

    run_dir     = _ROOT / f"results/N{args.n}_{args.pooling}"
    surface_csv = run_dir / "surface.csv"
    if not surface_csv.exists():
        print(f"Error: {surface_csv} not found. Run the main pipeline first."); sys.exit(1)

    surface_df = pd.read_csv(surface_csv)
    datasets   = ["gutenberg", "bnc_spoken"] if args.dataset == "both" else [args.dataset]
    sets       = [s.upper() for s in args.set]

    # Load existing annotations to avoid duplicates
    existing_keys: set[str] = set()
    if ANNOT.exists():
        existing = pd.read_csv(ANNOT)
        existing_keys = {
            f"{r.dataset}|{r.perturbation}|{r.layer}|{r.feature_index}"
            for r in existing.itertuples()
        }
    print(f"Existing annotations: {len(existing_keys)}")

    # Collect candidate rows
    all_rows = []
    for dataset in datasets:
        for perturbation in args.perturbation:
            print(f"\n[{dataset} / {perturbation}]")
            if args.layer is not None:
                all_rows += rows_for_layer(
                    dataset, perturbation, args.layer, run_dir, surface_df,
                    args.min_freq_lost, args.min_freq_rec, args.top_n, sets)
            else:
                for group_name, layers in LAYER_GROUPS.items():
                    all_rows += rows_for_group(
                        dataset, perturbation, group_name, layers, run_dir, surface_df,
                        args.min_freq_lost, args.min_freq_rec, args.top_n, sets)

    # Filter to only new features
    new_rows = [r for r in all_rows
                if f"{r['dataset']}|{r['perturbation']}|{r['layer']}|{r['feature_index']}"
                not in existing_keys]

    if not new_rows:
        print("\nNo new features to add — everything already in human_annotations.csv.")
        return

    df_new = pd.DataFrame(new_rows)

    # Ensure column order matches existing file (or create it)
    cols = ["dataset", "perturbation", "layer", "feature_index", "layer_group",
            "set", "neuronpedia_url", "description", "category"]
    df_new = df_new[cols]

    df_new.to_csv(ANNOT, mode="a", index=False, header=not ANNOT.exists(), encoding="utf-8")
    print(f"\nAppended {len(new_rows)} new features → {ANNOT}")
    print("Open the file, click the Neuronpedia links, and fill in description + category.")


if __name__ == "__main__":
    main()
