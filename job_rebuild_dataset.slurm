#!/bin/bash
# Rebuild results/N999_mean/dataset.csv from the re-extracted features (run after job_rerun_features.slurm).
# The previous dataset.csv is kept as dataset_markers_unmasked.csv for comparison.
#
#   sbatch --dependency=afterok:<JOBID_OF_job_rerun_features> job_rebuild_dataset.slurm
#SBATCH --job-name=rebuild
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_rebuild_%j.txt
#SBATCH --error=err_rebuild_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

R=results/N999_mean
cp -n $R/dataset.csv $R/dataset_markers_unmasked.csv
python src/build_dataset.py --layers all
echo "old vs new dataset rows:"; wc -l $R/dataset_markers_unmasked.csv $R/dataset.csv
