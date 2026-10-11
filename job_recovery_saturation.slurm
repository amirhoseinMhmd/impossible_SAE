#!/bin/bash
# Reviewer point W2: is the recovery rate saturated or driven by a few frequent features?
# Recomputes recovery/contamination with frequent features down-weighted (idf) or removed
# (document frequency >= 0.5 / 0.2, or the condition's top-10/50 most frequently lost features),
# and measures how concentrated the lost features are. CPU only; reads features/L*.npz.
# Submit:   sbatch job_recovery_saturation.slurm
# Output:   results/N999_mean/recovery_saturation_{lost_dist,by_lost,variants,summary,concentration}.csv
#SBATCH --job-name=rec_saturation
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_recsat_%j.txt
#SBATCH --error=err_recsat_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

python src/recovery_saturation.py --layers all
