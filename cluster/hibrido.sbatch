#!/bin/bash
# Solucion hibrida (experiments/09_hibrido): examen de una semilla a nivel 0, 0.5 y 1 de dinamica no modelada.
# SPEC con SEED donde va la semilla, p. ej.:
#   sbatch --array=0-9 --export=ALL,NAME=oraculo,CONFIG=configs/train_E_pert.yaml,SPEC="real:runs/E_pert/seed_SEED/best_model.zip" cluster/hibrido.sbatch
# Salida: runs/hibrido/<NAME>/seed_<S>/nivel_<L>/exam_eval_set_v1/
#SBATCH --job-name=hibrido
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/hibrido/$NAME/seed_$S
mkdir -p "$OUT"
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "hibrido:${SPEC//SEED/$S}" --config "$CONFIG" \
      --unmodeled-level $L --outdir "$OUT/nivel_$L" --workers 16 > "$OUT/nivel_$L.log" 2>&1
done
echo "[$(date +%T)] terminado"
