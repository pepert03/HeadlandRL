#!/bin/bash
# Classical baseline (Hybrid A* + tracker) on the exam, with unmodelled dynamics at level LEVEL.
# Deterministic: a single run per variant (VEH=real uses the true vehicle, nominal the Twizy).
#   sbatch --export=ALL,VEH=real,LEVEL=0 cluster/classical.sbatch
#SBATCH --job-name=classical
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
OUT=runs/classical_$VEH/level_$LEVEL
mkdir -p "$OUT"
echo "[$(date +%T)] classical $VEH level $LEVEL on $(hostname)"
uv run --no-sync python scripts/evaluate_regimes.py --model "classical:$VEH" --config configs/train_D.yaml \
    --unmodeled-level "$LEVEL" --outdir "$OUT" --workers 16 > "$OUT/exam.log" 2>&1
echo "[$(date +%T)] done"
