#!/bin/bash
# Recompute the Experiment 4 LOST-feature lists for all three perturbations on the current features
# (same rule as src/qualitative/qualitative_manual.py: lost-frequency >= 0.40, max over the layers of a group, top 10).
# Writes to a SEPARATE file; data/human_annotations.csv is not touched. Compare with the annotated features afterwards.
# Submit:   sbatch job_exp4_recompute.slurm
# Output:   results/N999_mean/exp4_candidates.csv  (description/category columns left empty)
#SBATCH --job-name=exp4_recompute
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_exp4recompute_%j.txt
#SBATCH --error=err_exp4recompute_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

python - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src/qualitative"); sys.path.insert(0, "src")
import qualitative_manual as q
q.ANNOT = Path("results/N999_mean/exp4_candidates.csv")
if q.ANNOT.exists():
    q.ANNOT.unlink()
for ds in ("bnc_spoken", "gutenberg"):
    sys.argv = ["qualitative_manual.py", "--dataset", ds, "--perturbation",
                "partialReverse", "localShuffle", "fullShuffle", "--set", "LOST"]
    q.main()
PY
