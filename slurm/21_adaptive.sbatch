#!/bin/bash
#SBATCH --job-name=kl-adaptive
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --account=mladen
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=shard:6
#SBATCH --array=0-5
# PREREGISTRATION.md 12a. Tasks 0-2: delta = 1 (texts of 11a); tasks 3-5: delta = 2 (generated here, same keys and prompts).
source slurm/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
i=$((SLURM_ARRAY_TASK_ID % 3)); dl=$((SLURM_ARRAY_TASK_ID / 3 + 1)); N=${KL_N_PROMPTS:-200}
if [ "$dl" = 1 ]; then gen=data/gen_power_$i.npz; else
  gen=data/gen_power_d2_$i.npz
  # the login environment points HF_HUB_CACHE at the shared read-only cache; OPT-1.3B is in our own cache
  HF_HUB_CACHE="$HF_HOME/hub" "$PY" -m kl.generate --key_file results/power_keys_$i.json --deltas 2 --n_prompts 400 --out $gen --cache
fi
"$PY" -m kl.paraphrase --gen $gen --n_prompts $N --out data/para_d${dl}_$i
"$PY" -m kl.para_detect --gen $gen --para data/para_d${dl}_$i --out results/adaptive_d${dl}_$i.json
