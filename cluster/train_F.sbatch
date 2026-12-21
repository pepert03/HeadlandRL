#!/bin/bash
# Step F: one seed per array task; each seed imitates the same seed
# of E, so it is queued with aftercorr (task i waits for task i of E):
#   sbatch --array=0-4 --dependency=aftercorr:<E job> --export=ALL,COND=F cluster/train_F.sbatch
# Exam with the map geometry and blind.
#SBATCH --job-name=headlandF
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/$COND/seed_$SEED
mkdir -p "$OUT"
echo "[$(date +%T)] $COND seed $SEED on $(hostname)"
uv run --no-sync python scripts/train_F.py --config "configs/train_$COND.yaml" --seed "$SEED" \
    >> "$OUT/train.log" 2>&1
for g in map blind; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/student_best.pt" \
      --config "configs/train_$COND.yaml" --geometry "$g" > "$OUT/exam_$g.log" 2>&1
done
echo "[$(date +%T)] done"
