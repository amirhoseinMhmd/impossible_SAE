#!/bin/bash
# Cross-lingual feature sharing by layer, re-analysed with chance, rescaling and minimal edits
# (src/crosslingual_overlap.py). Needs access to google/gemma-2-2b and google/gemma-2-9b.
# Smoke:  sbatch --export=ALL,MODEL=gemma-2-2b,ARGS="--n 5 --layers 0,12,25" job_crosslingual.slurm
# Full:   sbatch --export=ALL,MODEL=gemma-2-2b job_crosslingual.slurm
#         sbatch --export=ALL,MODEL=gemma-2-9b job_crosslingual.slurm
# Output: results/crosslingual/overlap_${MODEL}.csv
#SBATCH --job-name=xling
#SBATCH --time=04:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_xling_%j.txt
#SBATCH --error=err_xling_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate
# home is near quota: keep large model and SAE downloads on scratch (token stays in ~/.cache/huggingface)
export HF_HUB_CACHE=/scratch-shared/$USER/hf_hub
mkdir -p $HF_HUB_CACHE

python src/crosslingual_overlap.py --model ${MODEL:-gemma-2-2b} ${ARGS:-}
