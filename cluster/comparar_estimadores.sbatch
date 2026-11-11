#!/bin/bash
# Estimador clasico (minimos cuadrados) frente al alumno F_pert y al oraculo E_pert, con la
# dinamica no modelada a nivel 0, 0.5 y 1. Una semilla por tarea del array (todas usan la
# misma semilla de E_pert como politica).
#   sbatch --array=0-9 cluster/comparar_estimadores.sbatch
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
OUT=runs/comparar_estimadores/seed_$S
mkdir -p "$OUT"
echo "[$(date +%T)] seed $S en $(hostname)"
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "ls:runs/E_pert/seed_$S/best_model.zip" \
      --config configs/train_F_pert.yaml --unmodeled-level $L --outdir "$OUT/clasico_ls/nivel_$L" --workers 8 \
      > "$OUT/clasico_ls_$L.log" 2>&1
  uv run --no-sync python scripts/evaluate_regimes.py --model "runs/F_pert/seed_$S/student_best.pt" \
      --config configs/train_F_pert.yaml --geometry map --unmodeled-level $L \
      --outdir "$OUT/F_pert/nivel_$L" --workers 8 > "$OUT/F_pert_$L.log" 2>&1
  uv run --no-sync python scripts/evaluate_regimes.py --model "runs/E_pert/seed_$S/best_model.zip" \
      --config configs/train_E_pert.yaml --unmodeled-level $L --outdir "$OUT/E_pert/nivel_$L" --workers 8 \
      > "$OUT/E_pert_$L.log" 2>&1
done
echo "[$(date +%T)] terminado"
