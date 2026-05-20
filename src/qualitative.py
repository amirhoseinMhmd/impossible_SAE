"""
qualitative.py — export the most consistently lost/recovered SAE features
for manual inspection on Neuronpedia.

For each (dataset, perturbation) combination at a chosen layer, this script:
  1. Computes sentence-level LOST and RECOVERED feature sets.
  2. Counts how often each feature appears across sentences.
  3. Keeps only features present in >= MIN_FREQ fraction of sentences.
  4. Takes the top N by frequency.
  5. Writes a CSV with a Neuronpedia link and blank columns for manual
     description and category.

Output:
    results/N{n}_{pooling}/qualitative/L{layer}/{dataset}_{perturbation}.csv

Usage (from project root):
    python src/qualitative.py                        # gutenberg, auto layer
    python src/qualitative.py --layer 3              # gutenberg, layer 3
    python src/qualitative.py --dataset bnc_spoken   # bnc_spoken, auto layer
    python src/qualitative.py --dataset both         # all datasets, auto layer
    python src/qualitative.py --top-n 20 --min-freq 0.6
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── allow running from repo root ─────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    ACTIVE_MODE, HF_FILTER_PCT, N_SAMPLES, PERTURBATIONS,
    POOLING, RESULTS_DIR, THRESHOLD_VALUE, TOPK,
)

# ── constants ────────────────────────────────────────────────────────────────
NEURONPEDIA_BASE = "https://www.neuronpedia.org/gpt2-small/{layer}-res-jb/{feature_id}"
N_LAYERS = 12   # GPT-2 small: layers 0–11


# ── helpers ──────────────────────────────────────────────────────────────────

def neuronpedia_url(layer: int, feature_id: int) -> str:
    return NEURONPEDIA_BASE.format(layer=layer, feature_id=feature_id)


def to_active(F: np.ndarray) -> np.ndarray:
    """Binary active-feature mask, matching analysis.py logic."""
    if ACTIVE_MODE == "threshold":
        return F > THRESHOLD_VALUE
    elif ACTIVE_MODE == "topk":
        idx = np.argpartition(-F, kth=TOPK, axis=1)[:, :TOPK]
        B = np.zeros_like(F, dtype=bool)
        np.put_along_axis(B, idx, True, axis=1)
        return B
    raise ValueError(f"Unknown ACTIVE_MODE: {ACTIVE_MODE}")


def feature_frequencies(mask: np.ndarray) -> np.ndarray:
    """For each feature, fraction of sentences in which it is active in mask."""
    return mask.mean(axis=0)   # shape (n_features,)


def top_features(
    freq: np.ndarray,
    min_freq: float,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (feature_ids, frequencies) of features above min_freq, top_n by frequency."""
    above = np.where(freq >= min_freq)[0]
    if len(above) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    sorted_idx = above[np.argsort(-freq[above])]
    selected = sorted_idx[:top_n]
    return selected, freq[selected]


def auto_select_layer(run_dir: Path, datasets: list[str]) -> int:
    """Pick the layer with the largest mean J(O,R) - J(O,I) across conditions.

    Loads each L{layer}.npz and computes the gap for all rows belonging to
    the requested datasets. Falls back to layer 0 if no files are found.
    """
    surface_path = run_dir / "surface.csv"
    if not surface_path.exists():
        print("  surface.csv not found for auto-selection, defaulting to layer 0.")
        return 0

    df = pd.read_csv(surface_path)
    df = df[df["dataset"].isin(datasets)]

    best_layer, best_gap = 0, -np.inf

    for layer in range(N_LAYERS):
        feat_path = run_dir / "features" / f"L{layer}.npz"
        if not feat_path.exists():
            continue
        data = np.load(feat_path, allow_pickle=True)

        def _stack(arr):
            if arr.dtype == object:
                return np.stack([np.asarray(x) for x in arr])
            return arr

        F_o = _stack(data["orig"])[df.index]
        F_i = _stack(data["imp"])[df.index]
        F_r = _stack(data["rec"])[df.index]

        B_o = to_active(F_o)
        B_i = to_active(F_i)
        B_r = to_active(F_r)

        inter_oi = (B_o & B_i).sum(axis=1)
        union_oi = (B_o | B_i).sum(axis=1)
        inter_or = (B_o & B_r).sum(axis=1)
        union_or = (B_o | B_r).sum(axis=1)

        J_oi = np.where(union_oi > 0, inter_oi / union_oi, 1.0)
        J_or = np.where(union_or > 0, inter_or / union_or, 1.0)
        gap = float((J_or - J_oi).mean())

        if gap > best_gap:
            best_gap, best_layer = gap, layer

    print(f"  Auto-selected layer {best_layer} (mean ΔJ = {best_gap:.4f})")
    return best_layer


def build_csv(
    dataset: str,
    perturbation: str,
    layer: int,
    run_dir: Path,
    surface_df: pd.DataFrame,
    min_freq: float,
    top_n: int,
) -> pd.DataFrame | None:
    """Compute top lost/recovered features for one condition and return as DataFrame."""
    feat_path = run_dir / "features" / f"L{layer}.npz"
    if not feat_path.exists():
        print(f"  Missing {feat_path}, skipping.")
        return None

    # Row mask for this condition
    mask_rows = (surface_df["dataset"] == dataset) & (surface_df["perturbation"] == perturbation)
    if mask_rows.sum() == 0:
        print(f"  No rows for {dataset}/{perturbation}, skipping.")
        return None

    data = np.load(feat_path, allow_pickle=True)

    def _stack(arr):
        if arr.dtype == object:
            return np.stack([np.asarray(x) for x in arr])
        return arr

    idx = np.where(mask_rows.values)[0]
    F_o = _stack(data["orig"])[idx]
    F_i = _stack(data["imp"])[idx]
    F_r = _stack(data["rec"])[idx]

    n_sent = F_o.shape[0]

    B_o = to_active(F_o)
    B_i = to_active(F_i)
    B_r = to_active(F_r)

    lost_mask      = B_o & ~B_i          # features lost during perturbation
    recovered_mask = lost_mask & B_r     # lost features that came back

    freq_lost      = feature_frequencies(lost_mask)
    freq_recovered = feature_frequencies(recovered_mask)

    ids_lost,      freqs_lost      = top_features(freq_lost,      min_freq, top_n)
    ids_recovered, freqs_recovered = top_features(freq_recovered, min_freq, top_n)

    rows = []
    for fid, freq in zip(ids_lost, freqs_lost):
        rows.append({
            "feature_id":      int(fid),
            "set":             "LOST",
            "n_sentences":     int(round(freq * n_sent)),
            "frequency":       round(float(freq), 4),
            "neuronpedia_url": neuronpedia_url(layer, int(fid)),
            "description":     "",
            "category":        "",
        })
    for fid, freq in zip(ids_recovered, freqs_recovered):
        rows.append({
            "feature_id":      int(fid),
            "set":             "RECOVERED",
            "n_sentences":     int(round(freq * n_sent)),
            "frequency":       round(float(freq), 4),
            "neuronpedia_url": neuronpedia_url(layer, int(fid)),
            "description":     "",
            "category":        "",
        })

    if not rows:
        print(f"  No features above {min_freq:.0%} threshold for {dataset}/{perturbation}.")
        return None

    df = pd.DataFrame(rows)
    print(f"  {dataset}/{perturbation}: "
          f"{len(ids_lost)} LOST, {len(ids_recovered)} RECOVERED features "
          f"(threshold={min_freq:.0%}, n_sent={n_sent})")
    return df


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Export top lost/recovered SAE features for manual Neuronpedia lookup."
    )
    parser.add_argument(
        "--dataset", default="gutenberg",
        choices=["gutenberg", "bnc_spoken", "both"],
        help="Dataset(s) to analyse (default: gutenberg)",
    )
    parser.add_argument(
        "--layer", type=int, default=None,
        help="SAE layer to use. Omit to auto-select the layer with largest mean ΔJ.",
    )
    parser.add_argument(
        "--top-n", type=int, default=10,
        help="Number of top features to export per set (default: 10)",
    )
    parser.add_argument(
        "--min-freq", type=float, default=0.70,
        help="Minimum fraction of sentences a feature must appear in (default: 0.70)",
    )
    parser.add_argument(
        "--perturbation", nargs="+",
        default=["partialReverse", "localShuffle"],
        choices=["partialReverse", "localShuffle", "wordHop"],
        help="Perturbation(s) to analyse (default: partialReverse localShuffle)",
    )
    parser.add_argument(
        "--n", type=int, default=N_SAMPLES,
        help=f"N_SAMPLES used when running the pipeline (default: {N_SAMPLES})",
    )
    parser.add_argument(
        "--pooling", type=str, default=POOLING,
        help=f"Pooling strategy used (default: {POOLING})",
    )
    args = parser.parse_args()

    run_dir = Path(f"results/N{args.n}_{args.pooling}")
    surface_path = run_dir / "surface.csv"

    if not surface_path.exists():
        print(f"Error: surface file not found at {surface_path}")
        print("Run the pipeline first: python src/run.py")
        sys.exit(1)

    surface_df = pd.read_csv(surface_path)

    datasets = ["gutenberg", "bnc_spoken"] if args.dataset == "both" else [args.dataset]

    # Layer selection
    if args.layer is not None:
        layer = args.layer
        print(f"Using layer {layer} (specified by --layer)")
    else:
        print("Auto-selecting layer...")
        layer = auto_select_layer(run_dir, datasets)

    out_dir = run_dir / "qualitative" / f"L{layer}"
    os.makedirs(out_dir, exist_ok=True)

    print(f"\nSettings: layer={layer} | min_freq={args.min_freq:.0%} | top_n={args.top_n}")
    print(f"Output:   {out_dir}\n")

    for dataset in datasets:
        for perturbation in args.perturbation:
            print(f"[{dataset} / {perturbation}]")
            df = build_csv(
                dataset, perturbation, layer,
                run_dir, surface_df,
                min_freq=args.min_freq,
                top_n=args.top_n,
            )
            if df is not None:
                fname = out_dir / f"{dataset}_{perturbation}.csv"
                df.to_csv(fname, index=False)
                print(f"  Saved → {fname}")

    print("\nDone. Open the CSVs, click the Neuronpedia links, and fill in description + category.")


if __name__ == "__main__":
    main()
