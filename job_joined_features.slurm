#!/bin/bash
# Re-extract SAE features with PartialReverse tokens joined back into text (see src/join_perturbed.py).
# Writes to results/N999_mean_joined/ so the space-separated run in results/N999_mean/ is kept.
#
# Order:
#   1) python src/join_perturbed.py                         (login node, seconds; writes surface.csv)
#   2) sbatch job_joined_features.slurm                     (4 array tasks, 3 layers each)
#   3) sbatch --dependency=afterok:<JOBID_OF_STEP_2> job_joined_rebuild.slurm
#SBATCH --job-name=joinfeat
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-3
#SBATCH --output=out_joinfeat_%A_%a.txt
#SBATCH --error=err_joinfeat_%A_%a.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

export RESULTS_DIR=results/N999_mean_joined
LAYER_SETS=("0,1,2" "3,4,5" "6,7,8" "9,10,11")
python src/run.py --phase features --layers ${LAYER_SETS[$SLURM_ARRAY_TASK_ID]}
