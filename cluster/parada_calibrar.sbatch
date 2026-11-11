#!/bin/bash
# Alarma de parada (experiments/04_modelo_mundo_latente/parada.py): F_pert de la semilla de la tarea con la
# alarma, en 400 escenarios de la biblioteca de ENTRENAMIENTO a nivel 0,5, para una rejilla de ajustes.
#   sbatch --array=0-2 cluster/parada_calibrar.sbatch -> runs/mundo/parada_calib/r<x>_h<h>_p<k>/seed_<S>/
#SBATCH --job-name=paradacalib
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p runs/mundo/parada_calib/logs
for H in 3 5 10; do for R in 0.99 0.999 0.9999; do for K in 1 3; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --eval-set data/eval/selector_lib_v1.json --workers 16 \
      --model "parada:runs/F_pert/seed_$S/student_best.pt:runs/mundo/modelo.pt:riesgo=$R:h=$H:paciencia=$K" \
      --outdir runs/mundo/parada_calib/r${R}_h${H}_p${K}/seed_$S \
      > runs/mundo/parada_calib/logs/r${R}_h${H}_p${K}_seed_$S.log 2>&1
done; done; done
echo "[$(date +%T)] terminado"
