#!/bin/bash
#SBATCH --job-name=kl-audit
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
#SBATCH --array=0-9
source slurm/env.sh
"$PY" -m kl.audit --shard "$SLURM_ARRAY_TASK_ID" --nshards 10 --workers "${SLURM_CPUS_PER_TASK:-32}"
