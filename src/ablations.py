"""
ablations.py — How sensitive are the main thesis metrics to configuration choices?

Tests each ablation independently against the baseline config:
  Baseline  : mean pooling, threshold=0.01, markers masked

  Ablations :
    threshold=none    threshold=0 (any nonzero activation counts as active)
    threshold=0.05    higher threshold
    marker unmasked   marker tokens included in mean pool
    pool=max          max pooling instead of mean
    pool=sum          sum pooling instead of mean

Reports J(O,I), J(O,R), recovery rate, contamination rate for each config,
plus Jaccard between baseline and ablation feature sets (O, I, R separately)
to show whether the feature sets themselves change.

Runs all 4 perturbations × layers 0, 6, 11 × 50 sentences from Gutenberg.

Usage (from repo root):
    python src/ablations.py
"""

import sys, torch, numpy as np, pandas as pd
from pathlib import Path

_src  = Path(__file__).resolve().parent
_root = _src.parent
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_root))

from config import RESULTS_DIR
from sae_features import load_observer, load_sae, hook_for_layer, pool_features, _build_keep_mask
from utils.reverse import partial_reverse
from utils.utils import MARKER_REV

LAYERS       = [0, 6, 11]
PERTURBATIONS = ["wordHop", "partialReverse", "localShuffle", "fullShuffle"]
PERT_LABELS  = {
    "wordHop": "WordHop", "partialReverse": "PartialReverse",
    "localShuffle": "LocalShuffle", "fullShuffle": "FullShuffle",
}
N_SAMPLE = 50

BASELINE = {"label": "baseline",         "threshold": 0.01, "mask": True,  "pool": "mean"}
ABLATIONS = [
    {"label": "threshold=none",           "threshold": 0,    "mask": True,  "pool": "mean"},
    {"label": "threshold=0.05",           "threshold": 0.05, "mask": True,  "pool": "mean"},
    {"label": "marker unmasked",          "threshold": 0.01, "mask": False, "pool": "mean"},
    {"label": "pool=max",                 "threshold": 0.01, "mask": True,  "pool": "max"},
    {"label": "pool=sum",                 "threshold": 0.01, "mask": True,  "pool": "sum"},
]
ALL_CONFIGS = [BASELINE] + ABLATIONS

# ── helpers ───────────────────────────────────────────────────────────────────

def jaccard(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return inter / union if union > 0 else np.nan

def recovery_rate(o, i, r):
    lost = o & ~i
    return (lost & r).sum() / lost.sum() if lost.sum() > 0 else np.nan

def contamination_rate(o, i, r):
    noise = i & ~o
    return (noise & r).sum() / noise.sum() if noise.sum() > 0 else np.nan

def bos_only_mask(ids):
    """Mask only BOS; keep all other tokens including markers."""
    keep = [True] * len(ids)
    keep[0] = False
    return torch.tensor(keep, dtype=torch.bool)

def featurise(acts, ids, cfg):
    """Apply a config to raw SAE activations → binary feature vector."""
    km = _build_keep_mask(ids) if cfg["mask"] else bos_only_mask(ids)
    return pool_features(acts, cfg["pool"], km) > cfg["threshold"]

def get_acts(text, observer, sae, hook):
    """Forward pass → raw SAE activations + token ids."""
    tokens = observer.to_tokens(text)
    ids    = tokens[0].tolist()
    with torch.no_grad():
        _, cache = observer.run_with_cache(tokens, names_filter=[hook])
        acts = sae.encode(cache[hook])
    return acts, ids

# ── load data ─────────────────────────────────────────────────────────────────

surface = pd.read_csv(Path(RESULTS_DIR) / "surface.csv")

print("Loading observer model …")
observer = load_observer()

# Collect per-(layer, pert, config) means for CSV output at the end
_csv_records = []

# ── main loop ─────────────────────────────────────────────────────────────────

for layer in LAYERS:
    print(f"\nLoading SAE for layer {layer} …")
    sae  = load_sae(layer)
    hook = hook_for_layer(layer)

    for pert in PERTURBATIONS:
        rows = (
            surface[
                (surface["perturbation"] == pert) &
                (surface["dataset"] == "gutenberg")
            ]
            .head(N_SAMPLE)
        )
        n = len(rows)
        if n == 0:
            print(f"  [skip] no Gutenberg data for {pert}")
            continue

        # Accumulate per-sentence metrics for each config
        acc = {
            cfg["label"]: {"J_OI": [], "J_OR": [], "RR": [], "CR": [],
                           "O_stab": [], "I_stab": [], "R_stab": [],
                           "n_active_O": []}
            for cfg in ALL_CONFIGS
        }

        for _, row in rows.iterrows():
            # Raw activations for O, I, R (model runs once each per sentence)
            raw = {
                "O": get_acts(str(row["original"]),   observer, sae, hook),
                "I": get_acts(str(row["impossible"]),  observer, sae, hook),
                "R": get_acts(str(row["recovered"]),   observer, sae, hook),
            }

            # Binary feature vectors for every config
            vecs = {
                cfg["label"]: {
                    cond: featurise(acts, ids, cfg)
                    for cond, (acts, ids) in raw.items()
                }
                for cfg in ALL_CONFIGS
            }

            b_vecs = vecs[BASELINE["label"]]

            for cfg in ALL_CONFIGS:
                o = vecs[cfg["label"]]["O"]
                i = vecs[cfg["label"]]["I"]
                r = vecs[cfg["label"]]["R"]
                a = acc[cfg["label"]]
                a["J_OI"].append(jaccard(o, i))
                a["J_OR"].append(jaccard(o, r))
                a["RR"]  .append(recovery_rate(o, i, r))
                a["CR"]  .append(contamination_rate(o, i, r))
                a["n_active_O"].append(int(o.sum()))

                # Feature set stability vs baseline (not meaningful for baseline itself)
                if cfg["label"] != BASELINE["label"]:
                    a["O_stab"].append(jaccard(b_vecs["O"], o))
                    a["I_stab"].append(jaccard(b_vecs["I"], i))
                    a["R_stab"].append(jaccard(b_vecs["R"], r))

        # ── print block ───────────────────────────────────────────────────────

        print(f"\n{'='*90}")
        print(f"  Layer {layer}  |  {PERT_LABELS[pert]}  (n={n}, Gutenberg)")
        print(f"{'='*90}")
        hdr = f"  {'Config':<20}  {'J(O,I)':>7}  {'J(O,R)':>7}  {'RR':>7}  {'CR':>7}  {'n_act':>6}  |  {'O_stab':>7}  {'I_stab':>7}  {'R_stab':>7}"
        print(hdr)
        print("  " + "-" * 86)

        def mean(lst): return np.nanmean(lst) if lst else np.nan

        bm = {k: mean(v) for k, v in acc[BASELINE["label"]].items()}
        print(
            f"  {'baseline':<20}  {bm['J_OI']:>7.4f}  {bm['J_OR']:>7.4f}"
            f"  {bm['RR']:>7.4f}  {bm['CR']:>7.4f}  {bm['n_active_O']:>6.0f}  |"
            f"     ---      ---      ---"
        )

        # store baseline means for this (layer, pert)
        _csv_records.append({
            "config": "baseline", "layer": layer, "perturbation": pert,
            "J_OI": bm["J_OI"], "J_OR": bm["J_OR"], "RR": bm["RR"], "CR": bm["CR"],
        })

        for cfg in ABLATIONS:
            am = {k: mean(v) for k, v in acc[cfg["label"]].items()}
            dj_oi = am["J_OI"] - bm["J_OI"]
            dj_or = am["J_OR"] - bm["J_OR"]
            drr   = am["RR"]   - bm["RR"]
            dcr   = am["CR"]   - bm["CR"]

            o_s = f"{am['O_stab']:>7.4f}" if am["O_stab"] == am["O_stab"] else "    nan"
            i_s = f"{am['I_stab']:>7.4f}" if am["I_stab"] == am["I_stab"] else "    nan"
            r_s = f"{am['R_stab']:>7.4f}" if am["R_stab"] == am["R_stab"] else "    nan"

            print(
                f"  {cfg['label']:<20}  {am['J_OI']:>7.4f}  {am['J_OR']:>7.4f}"
                f"  {am['RR']:>7.4f}  {am['CR']:>7.4f}  {am['n_active_O']:>6.0f}  |"
                f"  {o_s}  {i_s}  {r_s}"
            )
            print(
                f"  {'Δ':<20}  {dj_oi:>+7.4f}  {dj_or:>+7.4f}"
                f"  {drr:>+7.4f}  {dcr:>+7.4f}"
            )

            _csv_records.append({
                "config": cfg["label"], "layer": layer, "perturbation": pert,
                "J_OI": am["J_OI"], "J_OR": am["J_OR"], "RR": am["RR"], "CR": am["CR"],
            })

print("\nDone.")

# ── CSV output ────────────────────────────────────────────────────────────────

_df_all = pd.DataFrame(_csv_records)

# Grand average across all layers and perturbations
_baseline_means = (
    _df_all[_df_all["config"] == "baseline"][["J_OI", "J_OR", "RR", "CR"]]
    .mean()
)

csv_rows = [{"config": "baseline",
             "J(O,I)": round(_baseline_means["J_OI"], 4),
             "J(O,R)": round(_baseline_means["J_OR"], 4),
             "RR":     round(_baseline_means["RR"],   4),
             "CR":     round(_baseline_means["CR"],   4),
             "Δ J(O,I)": "",  "Δ J(O,R)": "",  "Δ RR": "",  "Δ CR": ""}]

for abl in ABLATIONS:
    abl_means = (
        _df_all[_df_all["config"] == abl["label"]][["J_OI", "J_OR", "RR", "CR"]]
        .mean()
    )
    csv_rows.append({
        "config":    abl["label"],
        "J(O,I)":   round(abl_means["J_OI"], 4),
        "J(O,R)":   round(abl_means["J_OR"], 4),
        "RR":        round(abl_means["RR"],   4),
        "CR":        round(abl_means["CR"],   4),
        "Δ J(O,I)": round(abl_means["J_OI"] - _baseline_means["J_OI"], 4),
        "Δ J(O,R)": round(abl_means["J_OR"] - _baseline_means["J_OR"], 4),
        "Δ RR":      round(abl_means["RR"]   - _baseline_means["RR"],   4),
        "Δ CR":      round(abl_means["CR"]   - _baseline_means["CR"],   4),
    })

_out_csv = Path(RESULTS_DIR) / "ablations_summary.csv"
pd.DataFrame(csv_rows).to_csv(_out_csv, index=False)
print(f"Ablation summary -> {_out_csv}")


# ── MARKER REMOVAL CHECK ──────────────────────────────────────────────────────
# Does physically removing the PR marker token change J(O,I) at layer 0?
# Finding: the reversal itself accounts for most of the L0 Jaccard gap, not the
# marker. The marker adds only ~+0.036 on top.

print(f"\n{'='*90}")
print("  MARKER REMOVAL CHECK")
print("  PartialReverse at layer 0: J(O,I) with marker vs. marker physically removed")
print(f"{'='*90}")

_MARKER_LAYER = 0
_sae_m  = load_sae(_MARKER_LAYER)
_hook_m = hook_for_layer(_MARKER_LAYER)

def _strip_marker(text):
    return " ".join(text.replace(MARKER_REV, "").split())

_pr_rows = (
    surface[
        (surface["dataset"] == "gutenberg") &
        (surface["perturbation"] == "partialReverse")
    ]
    .head(N_SAMPLE)
)

_j_with, _j_without = [], []
for _, _row in _pr_rows.iterrows():
    _orig   = str(_row["original"])
    _pr     = partial_reverse(_orig)
    if _pr is None:
        continue
    _pr_stripped = _strip_marker(_pr)

    _acts_o,    _ids_o    = get_acts(_orig,       observer, _sae_m, _hook_m)
    _acts_w,    _ids_w    = get_acts(_pr,          observer, _sae_m, _hook_m)
    _acts_wout, _ids_wout = get_acts(_pr_stripped, observer, _sae_m, _hook_m)

    _o    = featurise(_acts_o,    _ids_o,    BASELINE)
    _iw   = featurise(_acts_w,    _ids_w,    BASELINE)
    _iwout = featurise(_acts_wout, _ids_wout, BASELINE)

    _j_with.append(jaccard(_o, _iw))
    _j_without.append(jaccard(_o, _iwout))

_m1 = np.nanmean(_j_with)
_m2 = np.nanmean(_j_without)
print(f"\n  PartialReverse — layer {_MARKER_LAYER} — n={len(_j_with)}")
print(f"  J(O,I) with marker    : {_m1:.4f}")
print(f"  J(O,I) without marker : {_m2:.4f}")
print(f"  Delta                 : {_m2 - _m1:+.4f}")
