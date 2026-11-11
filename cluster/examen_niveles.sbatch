#!/bin/bash
# Examen de una semilla con la dinamica no modelada a nivel 0, 0.5 y 1, para varios modelos.
# MODELOS: lista separada por espacios de NOMBRE (condicion de runs/); los .pt se examinan con
# la geometria del mapa. Salida: runs/<NOMBRE>/seed_<S>/niveles/nivel_<L>/exam_eval_set_v1/
#   sbatch --array=0-9 --export=ALL,MODELOS="E_full F_full F_full_jepa2" cluster/examen_niveles.sbatch
#SBATCH --job-name=niveles
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
for M in $MODELOS; do
  D=runs/$M/seed_$S
  if [[ -f "$D/student_best.pt" ]]; then ARGS=(--model "$D/student_best.pt" --geometry map); else ARGS=(--model "$D/best_model.zip"); fi
  for L in 0 0.5 1; do
    uv run --no-sync python scripts/evaluate_regimes.py "${ARGS[@]}" --config "configs/train_$M.yaml" \
        --unmodeled-level $L --outdir "$D/niveles/nivel_$L" --workers 8 > "$D/niveles_$L.log" 2>&1
  done
done
echo "[$(date +%T)] terminado"
