#!/bin/bash
# Null baselines for the SAE Jaccard curves (swap1 / drop1 / other-sentence), all 12 layers.
# Submit:   sbatch job_null_baselines.slurm
# Then:     python src/robustness_analysis.py      (picks up results/N999_mean/null_baselines.csv)
#SBATCH --job-name=null_baselines
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_null_%j.txt
#SBATCH --error=err_null_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

python src/null_baselines.py --n 300
