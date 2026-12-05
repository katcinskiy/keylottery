#!/bin/bash
#SBATCH --job-name=kl-audit-an
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --account=mladen
#SBATCH --partition=cpu
source slurm/env.sh
"$PY" -m kl.audit_analyze --dir results/audit --out report/audit.json
