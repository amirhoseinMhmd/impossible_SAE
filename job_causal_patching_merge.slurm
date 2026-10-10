#!/bin/bash
# Merge the per-layer steering results into results/N999_mean/causal_patching_v21.csv (the file that
# plot_causal.py and the paper tables read) and print the summary. The previous file is kept in
# results/N999_mean/prefix_markers_unmasked/.
#
#   sbatch --dependency=afterok:<JOBID_OF_job_causal_patching_rerun> job_causal_patching_merge.slurm
#SBATCH --job-name=cpmerge
#SBATCH --time=00:30:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_cpmerge_%j.txt
#SBATCH --error=err_cpmerge_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

R=results/N999_mean
mkdir -p $R/prefix_markers_unmasked
cp -n $R/causal_patching_v21.csv $R/prefix_markers_unmasked/causal_patching_v21.csv
python - <<'PY'
import pandas as pd
R = "results/N999_mean"
d = pd.concat([pd.read_csv(f"{R}/causal_patching_v21_L{L}.csv") for L in (3, 6, 9)], ignore_index=True)
d.to_csv(f"{R}/causal_patching_v21.csv", index=False)
print("merged rows:", len(d), "| layers:", sorted(d.layer.unique()),
      "| sentences per perturbation and layer:", d.groupby(["perturbation", "layer"]).sentence_idx.nunique().to_dict())
PY
python src/causal_patching.py --summarize --out $R/causal_patching_v21.csv
