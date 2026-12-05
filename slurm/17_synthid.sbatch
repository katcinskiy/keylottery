#!/bin/bash
#SBATCH --job-name=kl-synthid
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:40:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
#SBATCH --array=0-9
# SynthID-Text null + F5, one (text set, domain) per task; merge with --merge afterwards
source slurm/env.sh
CHK=""; [ "$SLURM_ARRAY_TASK_ID" = "0" ] && CHK="--check"
"$PY" explore/synthid_null.py $CHK --K 5000 --task "$SLURM_ARRAY_TASK_ID"
