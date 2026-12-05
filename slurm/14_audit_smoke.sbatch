#!/bin/bash
#SBATCH --job-name=kl-audit-smoke
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
source slurm/env.sh
"$PY" -m kl.audit --shard 0 --nshards 625 --workers 8 --out results/audit_smoke
