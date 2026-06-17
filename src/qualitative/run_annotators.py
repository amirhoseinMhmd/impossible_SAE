"""Run the full inter-annotator pipeline (stages 1–4) in sequence.

Usage (from repo root):
    python src/qualitative/run_annotators.py
    python src/qualitative/run_annotators.py --allow-missing   # inner-join if any model is incomplete
    python src/qualitative/run_annotators.py --start 2         # skip stage 1 (examples already fetched)
    python src/qualitative/run_annotators.py --start 3         # skip to agreement only
"""
import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

STAGES = [
    ("stage1_fetch.py",      []),
    ("stage2_fewshot.py",    []),
    ("stage3_agreement.py",  ["--split", "test"]),
    ("stage4_plot.py",       []),
]


def run_stage(script: Path, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(script)] + extra_args
    print(f"\n{'='*60}\n▶  {script.name}\n{'='*60}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n✗  {script.name} failed (exit {result.returncode}) — stopping.")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing", action="store_true",
                        help="Pass --allow-missing to stage4 (inner-join if a model is incomplete)")
    parser.add_argument("--start", type=int, default=1, metavar="N",
                        help="Start from stage N (1–4). Skips earlier stages.")
    args = parser.parse_args()

    for i, (script_name, extra) in enumerate(STAGES, start=1):
        if i < args.start:
            print(f"  (skipping stage {i}: {script_name})")
            continue
        script = HERE / script_name
        if script_name == "stage4_agreement.py" and args.allow_missing:
            extra = extra + ["--allow-missing"]
        run_stage(script, extra)

    print("\n✓  All stages complete.")


if __name__ == "__main__":
    main()
