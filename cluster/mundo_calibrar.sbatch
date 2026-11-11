#!/bin/bash
# Escudo (experiments/04): F_pert de la semilla de la tarea + escudo con varios umbrales, en 400 escenarios
# de la biblioteca de ENTRENAMIENTO a nivel 0,5. riesgo=1 es sin escudo. Opcional: H (horizonte imaginado,
# 10 pasos por defecto) y RIESGOS (lista de umbrales); con H distinto de 10 la carpeta acaba en _h<H>.
#   sbatch --array=0-2 cluster/mundo_calibrar.sbatch -> runs/mundo/calibracion/riesgo_<x>/seed_<S>/
#SBATCH --job-name=mundocalib
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
H=${H:-10}
SUF=""
[[ $H != 10 ]] && SUF="_h$H"
for R in ${RIESGOS:-1.0 0.9 0.7 0.5 0.3}; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --eval-set data/eval/selector_lib_v1.json --workers 16 \
      --model "escudo:runs/F_pert/seed_$S/student_best.pt:runs/mundo/modelo.pt:riesgo=$R:h=$H" \
      --outdir runs/mundo/calibracion/riesgo_$R$SUF/seed_$S
done
