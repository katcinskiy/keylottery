#!/bin/bash
#SBATCH --job-name=kl-gen-scr
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=shard:4
source slurm/env.sh
# the job peaks at 34.4 GiB of GPU memory; one shard is 9.6 GiB, hence 4 shards
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" -m tests.test_generate_cache
"$PY" -m kl.generate --key_file results/screen_gen_keys_union.json --deltas 1 --n_prompts 400 \
  --out data/gen_screen.npz --cache
