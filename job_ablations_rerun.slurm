#!/bin/bash
# Rerun the robustness ablations (threshold, marker unmasked, pooling) with the corrected pooling mask.
# Submit:   sbatch job_ablations_rerun.slurm
# Output:   results/N999_mean/ablations_summary.csv  (old copy is saved as ablations_summary_markers_unmasked.csv)
#SBATCH --job-name=ablations
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_ablations_%j.txt
#SBATCH --error=err_ablations_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

R=results/N999_mean
[ -f $R/ablations_summary.csv ] && [ ! -f $R/ablations_summary_markers_unmasked.csv ] && cp $R/ablations_summary.csv $R/ablations_summary_markers_unmasked.csv

python src/ablations.py
