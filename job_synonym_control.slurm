#!/bin/bash
# Synonym and position controls for the depth profile (src/synonym_control.py).
# Submit:   sbatch job_synonym_control.slurm
# Output:   results/N999_mean_joined/synonym_control.csv, *_edits.csv, *_summary.csv
#SBATCH --job-name=synctl
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_synctl_%j.txt
#SBATCH --error=err_synctl_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

RESULTS_DIR=results/N999_mean_joined python src/synonym_control.py --n 600
