#!/bin/bash
# Rerun the PartialReverse parts of Experiment 5, the null calibration and the Pythia observer on
# the joined-text Perturbed strings (results/N999_mean_joined/surface.csv, src/join_perturbed.py).
# Same flags and sentence samples as the space-separated runs; only PartialReverse is run.
#
#   sbatch job_joined_pr.slurm
#   sbatch --dependency=afterok:<JOBID> job_joined_pr_merge.slurm
#SBATCH --job-name=joinpr
#SBATCH --time=01:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-6
#SBATCH --output=out_joinpr_%A_%a.txt
#SBATCH --error=err_joinpr_%A_%a.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

export RESULTS_DIR=results/N999_mean_joined
R=$RESULTS_DIR
P="--perturbations partialReverse"
case $SLURM_ARRAY_TASK_ID in
    0|1|2) LAYERS=(3 6 9); L=${LAYERS[$SLURM_ARRAY_TASK_ID]}
           python src/causal_patching.py --layers $L --n 200 --k-ctrl 5 --alphas 0.25,0.5,2,4 --seed 42 $P \
               --out $R/causal_patching_v21_L${L}.csv ;;
    3) python src/causal_controls.py --n 200 --layers 3,6,9 --k-ctrl 3 $P --out $R/causal_controls.csv ;;
    4) python src/null_calibration.py --n 200 $P --out $R/null_calibration.csv ;;
    5) python src/observer_replication.py --layers 0,2,4 --n 500 --seed 0 $P ;;
    6) python src/oracle_decomposition.py --n 200 --layers 3,6,9 $P --out $R/oracle_decomposition.csv ;;
esac
