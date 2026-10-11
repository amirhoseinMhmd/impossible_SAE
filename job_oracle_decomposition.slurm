#!/bin/bash
# Reviewer point W3: exact decomposition of the Experiment 5 Oracle into Lost / Noise / shared-feature
# magnitude changes / below-threshold features / SAE error, each propagated alone and left out,
# scored with L2 (the paper's Delta_state), cosine distance, L2 after ln_final, and next-token KL.
# Same sentence sample (seed 42, 200 per condition) and layers as Experiment 5.
#
# Smoke test first:   sbatch --export=MODE=smoke job_oracle_decomposition.slurm
# Full run:           sbatch job_oracle_decomposition.slurm
# Output:             results/N999_mean/oracle_decomposition{,_summary}.csv
#SBATCH --job-name=oracle_dec
#SBATCH --time=03:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_oracle_%j.txt
#SBATCH --error=err_oracle_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

R=results/N999_mean
if [ "$MODE" = "smoke" ]; then
    python src/oracle_decomposition.py --n 3 --layers 6 --out $R/smoke_oracle_decomposition.csv
else
    python src/oracle_decomposition.py --n 200 --layers 3,6,9 --out $R/oracle_decomposition.csv
fi
