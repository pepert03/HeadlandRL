#!/bin/bash
# MPPI in the latent space (experiments/04), exploratory: full exam at levels 0, 0.5 and 1.
#SBATCH --job-name=mundomppi
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --workers 16 --model "mppi:runs/world/model.pt:n=256:T=20" --outdir runs/world/mppi/level_$L
done
