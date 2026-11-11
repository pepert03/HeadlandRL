#!/bin/bash
# Valor de la informacion privilegiada: examina el oraculo con mu real y con la dinamica en el
# centro del rango (vehiculo medio). Si apenas cambia, mejorar la estimacion no puede ayudar.
#   sbatch --array=0-9 --export=ALL,MODELOS="E_pert E_full" cluster/valor_info.sbatch
# Salida: runs/<M>/seed_<S>/mu_center_dyn/exam_eval_set_v1/
#SBATCH --job-name=valorinfo
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
for M in $MODELOS; do
  D=runs/$M/seed_$S
  uv run --no-sync python scripts/evaluate_regimes.py --model "$D/best_model.zip" --config "configs/train_$M.yaml" \
      --mu-mode center_dyn --workers 8 > "$D/valor_info.log" 2>&1
done
echo "[$(date +%T)] terminado"
