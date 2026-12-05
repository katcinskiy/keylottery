#!/bin/bash
#SBATCH --job-name=kl-many
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
source slurm/env.sh
"$PY" explore/many_providers.py
