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
        return list(range(0, 12))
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
    parser.add_argument(
        "--perturbation",
        default=None,
        metavar="PERTURBATION",
        help=(
            "Comma-separated perturbation name(s) to run, e.g. 'fullShuffle' or "
            "'localShuffle,fullShuffle'. Defaults to all perturbations in config.py. "
            "For --phase features, also filters which rows from the surface CSV are used."
        ),
    )
    args = parser.parse_args()

    # Resolve layer list
    if args.layers is not None:
        layers = parse_layers(args.layers)
    else:
        layers = SAE_LAYERS

    # Resolve perturbation filter
    perturbations = (
        [p.strip() for p in args.perturbation.split(",")]
        if args.perturbation else None
    )
    if perturbations:
        print(f"Perturbation filter: {perturbations}")

    # surface only 
    if args.phase == "surface":
        run_surface_pipeline(perturbations=perturbations)

    # features only 
    elif args.phase == "features":
        csv = surface_path()
        if not csv.exists():
            print(f"Error: surface file not found at {csv}")
            print("Run phase 1 first:  python src/run.py --phase surface")
            sys.exit(1)
        df_surface = pd.read_csv(csv)
        print(f"Loaded surface data: {len(df_surface)} rows from {csv}")
        if perturbations is not None:
            df_surface = df_surface[df_surface["perturbation"].isin(perturbations)].reset_index(drop=True)
            print(f"Filtered to perturbation(s) {perturbations}: {len(df_surface)} rows")
        print(f"Extracting features for layers: {layers}")
        observer = load_observer()
        for layer in layers:
            run_features_for_layer(layer, df_surface, observer)
        print(f"\nDone. Results in {run_dir()}/")

    #  all 
    else:
        print(f"Running full pipeline for layers: {layers}")
        run_all(layers, perturbations=perturbations)


if __name__ == "__main__":
    main()
