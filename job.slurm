#!/bin/bash
#SBATCH --job-name=impossible_run
#SBATCH --time=02:00:00
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=out_%j.txt
#SBATCH --error=err_%j.txt

module load 2023
module load Python/3.11.3-GCCcore-12.3.0

cd /home/mvdenhoorn/Impossible_projects

source .venv/bin/activate

CUDA_LAUNCH_BLOCKING=1 python src/run.py
