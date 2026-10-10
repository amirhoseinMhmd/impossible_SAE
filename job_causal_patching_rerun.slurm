#!/bin/bash
# Rerun the Experiment 5 steering experiment (causal_patching.py) with the corrected pooling mask.
# The old CSV used a mask that almost never excluded the WordHop / PartialReverse markers, so the
# NOISE sets and the steering of those two conditions were affected (the shuffles are not).
# Same settings as the original run: 200 sentences per dataset and perturbation, 5 control draws,
# alphas 0.25,0.5,2,4, seed 42, layers 3, 6 and 9 (one array task per layer).
#
#   J1=$(sbatch --parsable job_causal_patching_rerun.slurm)
#   sbatch --dependency=afterok:$J1 job_causal_patching_merge.slurm
#
# Per-layer outputs: results/N999_mean/causal_patching_v21_L<layer>.csv
#SBATCH --job-name=cpatch
#SBATCH --time=02:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-2
#SBATCH --output=out_cpatch_%A_%a.txt
#SBATCH --error=err_cpatch_%A_%a.txt

# adapt the module line to however the existing .venv was built
module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

LAYERS=(3 6 9)
L=${LAYERS[$SLURM_ARRAY_TASK_ID]}
python src/causal_patching.py --layers $L --n 200 --k-ctrl 5 --alphas 0.25,0.5,2,4 --seed 42 \
    --out results/N999_mean/causal_patching_v21_L${L}.csv
