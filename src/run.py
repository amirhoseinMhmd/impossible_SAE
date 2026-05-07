"""
run.py — entry point for the impossible-sentences pipeline.

Usage
-----
# Run everything (surface + all layers from config.SAE_LAYERS):
    python src/run.py

# Run everything for specific layers only:
    python src/run.py --layers 6
    python src/run.py --layers 3,6,9
    python src/run.py --layers all        # override to all 1-12

# Run only phase 1 (surface metrics, no SAE):
    python src/run.py --phase surface

# Run only phase 2 (SAE features) for specific layers,
# assumes surface_{N_SAMPLES}.csv already exists:
    python src/run.py --phase features --layers 6
    python src/run.py --phase features --layers all
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import SAE_LAYERS, RESULTS_DIR, N_SAMPLES
from pipeline import run_surface_pipeline, run_features_for_layer, run_all, surface_path, run_dir
from sae_features import load_observer


def parse_layers(arg: str) -> list[int]:
    if arg == "all":
        return list(range(1, 13))
    return [int(x.strip()) for x in arg.split(",")]


def main():
    parser = argparse.ArgumentParser(
        description="Run the impossible-sentences pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--layers",
        default=None,
        metavar="LAYERS",
        help=(
            "Comma-separated layer numbers, or 'all' for layers 1-12. "
            "Defaults to SAE_LAYERS in config.py."
        ),
    )
    parser.add_argument(
        "--phase",
        choices=["surface", "features", "all"],
        default="all",
        help=(
            "'surface' runs only phase 1 (recovery + surface metrics). "
            "'features' runs only phase 2 (SAE feature extraction, needs existing surface CSV). "
            "'all' runs both phases in sequence (default)."
        ),
    )
    args = parser.parse_args()

    # Resolve layer list
    if args.layers is not None:
        layers = parse_layers(args.layers)
    else:
        layers = SAE_LAYERS

    # ── surface only ──────────────────────────────────────────
    if args.phase == "surface":
        run_surface_pipeline()

    # ── features only ────────────────────────────────────────
    elif args.phase == "features":
        csv = surface_path()
        if not csv.exists():
            print(f"Error: surface file not found at {csv}")
            print("Run phase 1 first:  python src/run.py --phase surface")
            sys.exit(1)
        df_surface = pd.read_csv(csv)
        print(f"Loaded surface data: {len(df_surface)} rows from {csv}")
        print(f"Extracting features for layers: {layers}")
        observer = load_observer()
        for layer in layers:
            run_features_for_layer(layer, df_surface, observer)
        print(f"\nDone. Results in {run_dir()}/")

    # ── all ──────────────────────────────────────────────────
    else:
        print(f"Running full pipeline for layers: {layers}")
        run_all(layers)


if __name__ == "__main__":
    main()
