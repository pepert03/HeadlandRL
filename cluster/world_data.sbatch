#!/bin/bash
# World model (experiments/04): data from E_pert and F_pert of the task's seed, 1 M steps.
#   sbatch --array=0-3 cluster/world_data.sbatch -> data/world/data_seed<S>.npz
#SBATCH --job-name=mundodatos
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=17
#SBATCH --mem=24G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
uv run --no-sync python experiments/04_latent_world_model/collect_data.py --steps 1000000 --n-envs 16 --seed $S
