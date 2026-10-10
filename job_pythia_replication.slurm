#!/bin/bash
# Observer replication (Pythia-70M-deduped) with the corrected pooling mask (bare and after-a-space markers).
# Submit:   sbatch job_pythia_replication.slurm
# Output:   results/N999_mean/observer_replication_pythia-70m-deduped.csv  (old copy is saved as *_markers_unmasked.csv)
#SBATCH --job-name=pythia_rep
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_pythia_%j.txt
#SBATCH --error=err_pythia_%j.txt

module load 2023

cd /home/amohammadi/projects/impossible_SAE
source .venv/bin/activate

R=results/N999_mean
F=$R/observer_replication_pythia-70m-deduped.csv
[ -f $F ] && [ ! -f ${F%.csv}_markers_unmasked.csv ] && cp $F ${F%.csv}_markers_unmasked.csv

python src/observer_replication.py --layers 0,2,4 --n 500 --seed 0
