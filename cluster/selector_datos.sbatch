#!/bin/bash
# Datos para el selector del hibrido (experiments/09_hibrido): E_pert y F_pert de una semilla, y (en la
# tarea 0) el clasico real y nominal, en 400 escenarios de la biblioteca de ENTRENAMIENTO.
#   sbatch --array=0-9 cluster/selector_datos.sbatch   -> runs/selector/<modelo>/seed_<S>/exam_selector_lib_v1/
#SBATCH --job-name=selector
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
EV=data/eval/selector_lib_v1.json
run() { uv run --no-sync python scripts/evaluate_regimes.py --eval-set $EV --workers 16 "$@"; }
run --model runs/E_pert/seed_$S/best_model.zip --config configs/train_E_pert.yaml --outdir runs/selector/E_pert/seed_$S
run --model runs/F_pert/seed_$S/student_best.pt --geometry map --config configs/train_F_pert.yaml --outdir runs/selector/F_pert/seed_$S
if [[ $S == 0 ]]; then
  run --model clasico:real --config configs/train_D.yaml --outdir runs/selector/clasico_real
  run --model clasico:nominal --config configs/train_D.yaml --outdir runs/selector/clasico_nominal
fi
echo "[$(date +%T)] terminado"
