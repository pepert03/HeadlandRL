#!/bin/bash
# MPPI en el espacio latente (experiments/04), exploratorio: examen completo a nivel 0, 0,5 y 1.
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
      --workers 16 --model "mppi:runs/mundo/modelo.pt:n=256:T=20" --outdir runs/mundo/mppi/nivel_$L
done
