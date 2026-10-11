#!/bin/bash
# Build results/N999_mean_joined/dataset.csv from the joined-text features (after job_joined_features.slurm).
#
#   sbatch --dependency=afterok:<JOBID_OF_job_joined_features> job_joined_rebuild.slurm
#SBATCH --job-name=joinbuild
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_joinbuild_%j.txt
#SBATCH --error=err_joinbuild_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

export RESULTS_DIR=results/N999_mean_joined
python src/build_dataset.py --layers all
wc -l results/N999_mean/dataset.csv $RESULTS_DIR/dataset.csv
