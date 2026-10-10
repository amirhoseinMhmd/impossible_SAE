#!/bin/bash
# Regenerate the main figures from the rebuilt dataset.csv and the merged causal_patching_v21.csv (no GPU work, but the account only has GPU budget).
# Submit:   sbatch job_figures.slurm
# Output:   results/N999_mean/figures/{avg,L6}/*.png and report/exp5_dose_response.png
#SBATCH --job-name=figures
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_figures_%j.txt
#SBATCH --error=err_figures_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

python src/plot.py
python src/plot.py --layer 6
mkdir -p report
python src/plot_causal.py
