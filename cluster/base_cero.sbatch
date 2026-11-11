#!/bin/bash
# Diagnostico del RL residual (experiments/09_hibrido/base_cero.py): 4 variantes en paralelo.
#SBATCH --job-name=basecero
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export OMP_NUM_THREADS=1
for m in astar guia; do for L in 0 0.5; do
  uv run --no-sync python experiments/09_hibrido/base_cero.py --modo $m --nivel $L -n 40 > runs/slurm/basecero_${m}_$L.log 2>&1 &
done; done
wait
tail -qn1 runs/slurm/basecero_*.log
