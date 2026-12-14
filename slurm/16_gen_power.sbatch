#!/bin/bash
#SBATCH --job-name=kl-gen-pow
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=shard:4
#SBATCH --array=0-2
source slurm/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
i=$SLURM_ARRAY_TASK_ID
if [ "$i" = 0 ]; then
  "$PY" explore/select_power_keys.py
else
  # task 0 writes the key files; wait for them for at most 20 minutes
  for t in $(seq 240); do [ -f results/power_keys_2.json ] && break; sleep 5; done
  [ -f results/power_keys_2.json ] || { echo "ERROR: results/power_keys_2.json missing"; exit 1; }
  sleep 3
fi
"$PY" -m kl.generate --key_file results/power_keys_$i.json --deltas 1 --n_prompts 400 --out data/gen_power_$i.npz --cache
"$PY" -m kl.power --gen data/gen_power_$i.npz --out results/power_final_$i.json --null_keys 0
