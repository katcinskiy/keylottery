#!/bin/bash
#SBATCH --job-name=kl-report
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=cpu
source slurm/env.sh
# tables (kl.analyze), checks C0-C9 (kl.claims) and figures
"$PY" -m kl.analyze --results results --out report
"$PY" -m kl.claims --results results --report report
"$PY" -m kl.figures --results results --out report/fig
