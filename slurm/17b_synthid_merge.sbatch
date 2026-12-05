#!/bin/bash
#SBATCH --job-name=kl-synthid-m
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
source slurm/env.sh
"$PY" explore/synthid_null.py --merge
