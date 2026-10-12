#!/bin/bash
# Rerun the robustness ablations (threshold, marker unmasked, pooling) with PartialReverse read as
# joined text (results/N999_mean_joined/surface.csv, src/join_perturbed.py).
# Submit:   sbatch job_ablations_joined.slurm
# Output:   results/N999_mean_joined/ablations_summary.csv
#SBATCH --job-name=abljoin
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_abljoin_%j.txt
#SBATCH --error=err_abljoin_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

RESULTS_DIR=results/N999_mean_joined python src/ablations.py
