#!/bin/bash
# Second, modern observer: Gemma-2-2B with Gemma Scope residual SAEs (src/gemma_observer.py).
# Needs accepted access to google/gemma-2-2b for the token in ~/.cache/huggingface/token.
# Smoke test:  sbatch --export=ALL,SMOKE=1 job_gemma_observer.slurm
# Full run:    sbatch job_gemma_observer.slurm
# Output:      results/N999_mean_joined/gemma_observer.csv, gemma_marker_check.csv
#SBATCH --job-name=gemma_obs
#SBATCH --time=05:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_gemma_%j.txt
#SBATCH --error=err_gemma_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate
export RESULTS_DIR=results/N999_mean_joined

if [ -n "$SMOKE" ]; then
    python src/gemma_observer.py --n 10 --layers 0,12,25 --out $RESULTS_DIR/smoke_gemma_observer.csv
else
    python src/gemma_observer.py
fi
