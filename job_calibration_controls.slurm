#!/bin/bash
# Null calibration (task 0) and Experiment 5 controls (task 1), one array task each.
# Controls use 200 sentences per condition (the same sentences as Table 3: the n=100 sample is a prefix
# of the n=200 sample with the same seed). Run AFTER the pooling-mask fix (see job_rerun_features.slurm).
#
# 1) Smoke test first (about 10 minutes, tiny sample, separate output files):
#       sbatch --time=00:20:00 --export=ALL,MODE=smoke job_calibration_controls.slurm
#    Check err_calctl_*.txt and the summary at the end of out_calctl_*.txt, then
# 2) Full run:
#       sbatch job_calibration_controls.slurm
#
# Outputs (full):  results/N999_mean/null_calibration.csv, results/N999_mean/causal_controls.csv
# Outputs (smoke): results/N999_mean/smoke_null_calibration.csv, results/N999_mean/smoke_causal_controls.csv
# Re-print a summary any time (no GPU needed):
#       python src/null_calibration.py --summarize [--out <csv>]
#       python src/causal_controls.py  --summarize [--out <csv>]
#SBATCH --job-name=calctl
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-1
#SBATCH --output=out_calctl_%A_%a.txt
#SBATCH --error=err_calctl_%A_%a.txt

# adapt the module line to however the existing .venv was built
module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

R=results/N999_mean

if [ "$MODE" = "smoke" ]; then
    case $SLURM_ARRAY_TASK_ID in
        0) python src/null_calibration.py --n 3 --layers 3,9 --out $R/smoke_null_calibration.csv ;;
        1) python src/causal_controls.py  --n 3 --layers 3 --k-ctrl 1 --out $R/smoke_causal_controls.csv ;;
    esac
else
    case $SLURM_ARRAY_TASK_ID in
        0) python src/null_calibration.py --n 200 --out $R/null_calibration.csv ;;
        1) python src/causal_controls.py  --n 200 --layers 3,6,9 --k-ctrl 3 --out $R/causal_controls.csv ;;
    esac
fi
