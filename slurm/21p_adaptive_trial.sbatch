#!/bin/bash
#SBATCH --job-name=kl-adaptive-trial
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=shard:4
# Timing and code check only (2 keys x 32 prompts); its numbers are not used.
source slurm/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f data/trial_para_*
"$PY" -m kl.paraphrase --gen data/gen_power_0.npz --n_prompts 32 --max_keys 2 --out data/trial_para
"$PY" -m kl.para_detect --gen data/gen_power_0.npz --para data/trial_para --out results/trial_adaptive.json
nvidia-smi --query-gpu=memory.total,memory.used --format=csv
