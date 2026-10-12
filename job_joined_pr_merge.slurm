#!/bin/bash
# Merge the per-layer PartialReverse steering runs on joined text and print the summaries.
#
#   sbatch --dependency=afterok:<JOBID_OF_job_joined_pr> job_joined_pr_merge.slurm
#SBATCH --job-name=joinprm
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_joinprm_%j.txt
#SBATCH --error=err_joinprm_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

export RESULTS_DIR=results/N999_mean_joined
R=$RESULTS_DIR
python - <<'PY'
import pandas as pd
R = "results/N999_mean_joined"
d = pd.concat([pd.read_csv(f"{R}/causal_patching_v21_L{L}.csv") for L in (3, 6, 9)], ignore_index=True)
d.to_csv(f"{R}/causal_patching_v21.csv", index=False)
print("merged rows:", len(d), "| sentences per perturbation and layer:",
      d.groupby(["perturbation", "layer"]).sentence_idx.nunique().to_dict())
PY
python src/causal_patching.py --summarize --out $R/causal_patching_v21.csv
python src/causal_controls.py --summarize --out $R/causal_controls.csv
python src/oracle_decomposition.py --summarize --out $R/oracle_decomposition.csv
