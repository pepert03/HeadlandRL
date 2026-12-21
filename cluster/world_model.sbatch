#!/bin/bash
# World model (experiments/04): training on the data from the 4 seeds -> runs/world/model.pt
#SBATCH --job-name=mundomodelo
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
uv run --no-sync python experiments/04_latent_world_model/train_model.py --data data/world/data_seed*.npz \
    --steps 30000 --threads 4 --max-hours 5.6 --out runs/world/model.pt
