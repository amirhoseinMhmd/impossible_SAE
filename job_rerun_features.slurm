#!/bin/bash
# Rerun the SAE feature extraction (phase 2) for ALL conditions after the pooling-mask fix.
# The old mask almost never matched the perturbation markers, so features of the WordHop and
# PartialReverse inputs included the marker fragments. Phase 1 (surface.csv) is unaffected and is reused.
#
# Order:
#   1) python tests/test_keep_mask.py                       (on any node; checks the fix)
#   2) sbatch job_rerun_features.slurm                      (4 array tasks, 3 layers each)
#   3) sbatch --dependency=afterok:<JOBID_OF_STEP_2> job_rebuild_dataset.slurm
#
# Each task writes results/N999_mean/features/L<layer>.npz (existing files are skipped, so a
# failed task can simply be resubmitted).
#SBATCH --job-name=refeat
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-3
#SBATCH --output=out_refeat_%A_%a.txt
#SBATCH --error=err_refeat_%A_%a.txt

# adapt the module line to however the existing .venv was built
module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

LAYER_SETS=("0,1,2" "3,4,5" "6,7,8" "9,10,11")
python src/run.py --phase features --layers ${LAYER_SETS[$SLURM_ARRAY_TASK_ID]}
