#!/bin/bash
#SBATCH --job-name=kl-aaronson-m
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
source slurm/env.sh
"$PY" explore/aaronson_null.py --merge
