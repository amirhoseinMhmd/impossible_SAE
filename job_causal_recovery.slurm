#!/bin/bash
# Experiment 7: causal interventions on the fine-tuned recovery models.
# One array task per layer. First run the sanity check once:
#     sbatch --array=0 --export=ALL,MODE=selfcheck job_causal_recovery.slurm
# then the real run:
#     sbatch job_causal_recovery.slurm
# Afterwards (login node is fine; no torch import happens in --summarize):
#     python src/causal_recovery_model.py --summarize --out results/N999_mean/causal_recovery_L3.csv,results/N999_mean/causal_recovery_L6.csv,results/N999_mean/causal_recovery_L9.csv
#SBATCH --job-name=causal_recovery
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-2
#SBATCH --output=out_causal_%A_%a.txt
#SBATCH --error=err_causal_%A_%a.txt

# adapt the module line to however the existing .venv was built
module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

LAYERS=(3 6 9)
L=${LAYERS[$SLURM_ARRAY_TASK_ID]}

if [ "$MODE" = "selfcheck" ]; then
    python src/causal_recovery_model.py --selfcheck
else
    python src/causal_recovery_model.py --layers $L --n 100 --k-ctrl 3 --alphas 0.5,2 \
        --out results/N999_mean/causal_recovery_L${L}.csv
fi
