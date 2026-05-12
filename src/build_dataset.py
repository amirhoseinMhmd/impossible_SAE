"""
build_dataset.py — combine surface metrics and SAE features into one flat dataframe.

One row per (sentence × layer). Covers all conditions (dataset × perturbation)
and all requested SAE layers.  Output is a single CSV suitable for modelling
and visualisation.

Usage (from repo root):
    python src/build_dataset.py                        # uses config defaults
    python src/build_dataset.py --layers 3,6,9,12
    python src/build_dataset.py --layers all
    python src/build_dataset.py --threshold 0.05
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import N_SAMPLES, POOLING, RESULTS_DIR, SAE_LAYERS


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_layers(arg: str) -> list[int]:
    if arg == "all":
        return list(range(1, 13))
    return [int(x.strip()) for x in arg.split(",")]


parser = argparse.ArgumentParser(description="Build combined per-sentence dataset.")
parser.add_argument("--layers",    default=None, help="Comma-separated layers or 'all'. Default: SAE_LAYERS from config.")
parser.add_argument("--threshold", type=float,   default=0.01, help="Activation threshold for binary active-feature metrics (default: 0.01).")
parser.add_argument("--topk",      type=int,     default=None, help="If set, use top-k instead of threshold.")
args = parser.parse_args()

layers    = parse_layers(args.layers) if args.layers else SAE_LAYERS
threshold = args.threshold
topk      = args.topk
use_topk  = topk is not None

RUN_DIR      = Path(RESULTS_DIR)
SURFACE_PATH = RUN_DIR / "surface.csv"
FEATURES_DIR = RUN_DIR / "features"
OUT_PATH     = RUN_DIR / "dataset.csv"

print(f"Run dir   : {RUN_DIR}")
print(f"Layers    : {layers}")
print(f"Active    : {'top-' + str(topk) if use_topk else 'threshold=' + str(threshold)}")
print(f"Output    : {OUT_PATH}")

if not SURFACE_PATH.exists():
    print(f"\nError: surface file not found at {SURFACE_PATH}")
    print("Run phase 1 first:  python src/run.py --phase surface")
    sys.exit(1)


# ── helpers ───────────────────────────────────────────────────────────────────

def to_active(F: np.ndarray) -> np.ndarray:
    """Boolean active-feature mask, shape (n, d)."""
    if use_topk:
        idx = np.argpartition(-F, kth=topk, axis=1)[:, :topk]
        B = np.zeros_like(F, dtype=bool)
        np.put_along_axis(B, idx, True, axis=1)
        return B
    return F > threshold


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Element-wise division; returns NaN where denominator is 0."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def jaccard_binary(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    inter = (A & B).sum(axis=1).astype(float)
    union = (A | B).sum(axis=1).astype(float)
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 1.0)


def jaccard_weighted(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Magnitude (soft) Jaccard: sum(min) / sum(max)."""
    num = np.minimum(A, B).sum(axis=1)
    den = np.maximum(A, B).sum(axis=1)
    return safe_div(num, den)


def l2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.linalg.norm(A - B, axis=1)


def cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    num = (A * B).sum(axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return safe_div(num, den)


def sae_metrics_for_layer(F_o, F_i, F_r, layer: int) -> pd.DataFrame:
    """Compute all per-sentence SAE metrics for one layer."""
    B_o = to_active(F_o)
    B_i = to_active(F_i)
    B_r = to_active(F_r)

    # ── lost features: in orig but not in imp ─────────────────────────────
    lost_mask   = B_o & ~B_i
    n_lost      = lost_mask.sum(axis=1).astype(float)
    n_recovered = (lost_mask & B_r).sum(axis=1).astype(float)
    recovery_rate = safe_div(n_recovered, n_lost)

    # magnitude-weighted recovery: how much of the lost activation is restored?
    lost_mag     = (F_o * lost_mask).sum(axis=1)
    rec_mag_cap  = (np.minimum(F_r, F_o) * lost_mask).sum(axis=1)
    mag_recovery_rate = safe_div(rec_mag_cap, lost_mag)

    # ── noise features: in imp but not in orig ────────────────────────────
    noise_mask  = B_i & ~B_o
    n_noise     = noise_mask.sum(axis=1).astype(float)
    n_kept_noise = (noise_mask & B_r).sum(axis=1).astype(float)
    contamination_rate = safe_div(n_kept_noise, n_noise)   # "kept noise rate"

    # magnitude-weighted contamination
    noise_mag        = (F_i * noise_mask).sum(axis=1)
    kept_noise_mag   = (np.minimum(F_r, F_i) * noise_mask).sum(axis=1)
    mag_contamination_rate = safe_div(kept_noise_mag, noise_mag)

    # ── Jaccard ───────────────────────────────────────────────────────────
    J_oi = jaccard_binary(B_o, B_i)
    J_or = jaccard_binary(B_o, B_r)
    delta_J = J_or - J_oi

    wJ_oi = jaccard_weighted(F_o, F_i)
    wJ_or = jaccard_weighted(F_o, F_r)
    w_delta_J = wJ_or - wJ_oi

    # ── distances ─────────────────────────────────────────────────────────
    l2_oi = l2(F_o, F_i)
    l2_or = l2(F_o, F_r)

    cos_oi = cosine(F_o, F_i)
    cos_or = cosine(F_o, F_r)

    return pd.DataFrame({
        "layer": layer,

        # binary set metrics
        "n_active_orig":          B_o.sum(axis=1),
        "n_active_imp":           B_i.sum(axis=1),
        "n_active_rec":           B_r.sum(axis=1),
        "n_lost":                 n_lost,
        "n_recovered":            n_recovered,
        "n_noise":                n_noise,
        "n_kept_noise":           n_kept_noise,
        "recovery_rate":          recovery_rate,
        "contamination_rate":     contamination_rate,

        # magnitude-weighted
        "mag_recovery_rate":      mag_recovery_rate,
        "mag_contamination_rate": mag_contamination_rate,

        # Jaccard
        "J_orig_imp":             J_oi,
        "J_orig_rec":             J_or,
        "delta_J":                delta_J,
        "wJ_orig_imp":            wJ_oi,
        "wJ_orig_rec":            wJ_or,
        "w_delta_J":              w_delta_J,

        # distances
        "l2_orig_imp":            l2_oi,
        "l2_orig_rec":            l2_or,
        "cosine_orig_imp":        cos_oi,
        "cosine_orig_rec":        cos_or,
    })


# ── load surface CSV ──────────────────────────────────────────────────────────

df_surface = pd.read_csv(SURFACE_PATH).reset_index(drop=True)
df_surface.index.name = "sentence_idx"
df_surface = df_surface.reset_index()   # sentence_idx becomes a column

# derived surface columns
df_surface["orig_wlen"]      = df_surface["original"].str.split().str.len()
df_surface["is_passthrough"] = (df_surface["impossible"] == df_surface["original"])

print(f"\nSurface CSV: {len(df_surface)} rows, {len(df_surface.columns)} columns")


# ── build combined dataframe layer by layer ───────────────────────────────────

def stack_to_2d(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == object:
        return np.stack([np.asarray(x) for x in arr])
    return arr


frames = []

for layer in layers:
    feat_path = FEATURES_DIR / f"L{layer}.npz"
    if not feat_path.exists():
        print(f"  [skip] L{layer}: features file not found at {feat_path}")
        continue

    data = np.load(feat_path, allow_pickle=True)
    F_o = stack_to_2d(data["orig"])
    F_i = stack_to_2d(data["imp"])
    F_r = stack_to_2d(data["rec"])

    if F_o.shape[0] != len(df_surface):
        print(f"  [skip] L{layer}: row count mismatch "
              f"(features={F_o.shape[0]}, surface={len(df_surface)})")
        continue

    print(f"  L{layer}: {F_o.shape[0]} sentences, {F_o.shape[1]} features")
    sae_df = sae_metrics_for_layer(F_o, F_i, F_r, layer)

    # join with surface (reset index so concat aligns correctly)
    merged = pd.concat([df_surface.reset_index(drop=True),
                        sae_df.reset_index(drop=True)], axis=1)
    frames.append(merged)


if not frames:
    print("\nNo layers could be loaded. Exiting.")
    sys.exit(1)

df_combined = pd.concat(frames, ignore_index=True)

# column order: identifiers first, then surface, then SAE
id_cols      = ["sentence_idx", "layer", "dataset", "perturbation",
                "original", "impossible", "recovered"]
surface_cols = ["orig_wlen", "is_passthrough",
                "bleu_rec", "bleu_imp",
                "em_rec", "em_imp",
                "dep_f1_rec", "dep_f1_imp",
                "bert_f1_rec", "bert_f1_imp",
                "adl_orig", "adl_imp", "adl_rec",
                "ppl_orig", "ppl_imp_kept", "ppl_imp_stripped", "ppl_rec"]
sae_cols     = [c for c in df_combined.columns
                if c not in id_cols + surface_cols]

df_combined  = df_combined[id_cols + surface_cols + sae_cols]

df_combined.to_csv(OUT_PATH, index=False)

print(f"\nCombined dataset: {len(df_combined)} rows × {len(df_combined.columns)} columns")
print(f"  = {len(df_surface)} sentences × {len(frames)} layers")
print(f"\nColumns ({len(df_combined.columns)}):")
for c in df_combined.columns:
    print(f"  {c}")
print(f"\nSaved to {OUT_PATH}")
