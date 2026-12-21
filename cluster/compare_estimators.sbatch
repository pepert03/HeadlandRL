#!/bin/bash
# Classical estimator (least squares) versus the F_pert student and the E_pert oracle, with
# unmodelled dynamics at levels 0, 0.5 and 1. One seed per array task (all use the
# same E_pert seed as the policy).
#   sbatch --array=0-9 cluster/compare_estimators.sbatch
#SBATCH --job-name=estimadores
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/compare_estimators/seed_$S
mkdir -p "$OUT"
echo "[$(date +%T)] seed $S on $(hostname)"
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "ls:runs/E_pert/seed_$S/best_model.zip" \
      --config configs/train_F_pert.yaml --unmodeled-level $L --outdir "$OUT/classical_ls/level_$L" --workers 8 \
      > "$OUT/classical_ls_$L.log" 2>&1
  uv run --no-sync python scripts/evaluate_regimes.py --model "runs/F_pert/seed_$S/student_best.pt" \
      --config configs/train_F_pert.yaml --geometry map --unmodeled-level $L \
      --outdir "$OUT/F_pert/level_$L" --workers 8 > "$OUT/F_pert_$L.log" 2>&1
  uv run --no-sync python scripts/evaluate_regimes.py --model "runs/E_pert/seed_$S/best_model.zip" \
      --config configs/train_E_pert.yaml --unmodeled-level $L --outdir "$OUT/E_pert/level_$L" --workers 8 \
      > "$OUT/E_pert_$L.log" 2>&1
done
echo "[$(date +%T)] done"
