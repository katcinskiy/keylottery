#!/bin/bash
#SBATCH --job-name=kl-aaronson
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
#SBATCH --array=0-9
# exponential (Aaronson / Gumbel) watermark null, one (text set, domain) per task; merge with 20b
source slurm/env.sh
"$PY" explore/aaronson_null.py --task "$SLURM_ARRAY_TASK_ID"
