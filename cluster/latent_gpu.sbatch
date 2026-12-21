#!/bin/bash
# Experiment 21 with a GPU: the learner on an A100 and the drivers on CPU.
#   sbatch --array=0-2 --export=ALL,ARGS="--round 2 --width 512 --root runs/latent21c --hours 5.3" cluster/latent_gpu.sbatch
# Uses the separate environment .venv_gpu (torch with CUDA); the normal .venv keeps CPU torch.
#SBATCH --job-name=lat21gpu
#SBATCH --partition=short
#SBATCH --time=05:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
echo "[$(date +%T)] $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
.venv_gpu/bin/python experiments/21_latent/train_latent.py --seed "${SLURM_ARRAY_TASK_ID:-0}" \
  --cores "$SLURM_CPUS_PER_TASK" --threads 2 --device cuda ${ARGS:-}
echo "[$(date +%T)] done"
