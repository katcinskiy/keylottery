#!/bin/bash
#SBATCH --job-name=kl-adaptive-m
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
# PREREGISTRATION.md 12a: the table of the paraphrase attack from the six results/adaptive_d*_*.json files.
source slurm/env.sh
"$PY" explore/adaptive_final.py
