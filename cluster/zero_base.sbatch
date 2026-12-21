#!/bin/bash
# Diagnostic of the residual RL (experiments/09_hybrid/zero_baseline.py): 4 variants in parallel.
#SBATCH --job-name=zerobase
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export OMP_NUM_THREADS=1
for m in astar guide; do for L in 0 0.5; do
  uv run --no-sync python experiments/09_hybrid/zero_baseline.py --mode $m --level $L -n 40 > runs/slurm/zerobase_${m}_$L.log 2>&1 &
done; done
wait
tail -qn1 runs/slurm/zerobase_*.log
