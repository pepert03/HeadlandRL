#!/bin/bash
# Selector del hibrido (experiments/09_hibrido): exito del RELEVO (clasico + relevo por atasco) en los 400
# escenarios de la biblioteca, nivel 0 como el resto de datos del selector. Una semilla por tarea.
#   sbatch --array=0-9 cluster/selector_relevo.sbatch -> runs/selector/relevo/{oraculo,desplegable}/seed_<S>/
#SBATCH --job-name=selrelevo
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
run --model "hibrido:real:runs/E_pert/seed_$S/best_model.zip" --config configs/train_E_pert.yaml \
    --outdir runs/selector/relevo/oraculo/seed_$S
run --model "hibrido:nominal:runs/F_pert/seed_$S/student_best.pt" --config configs/train_F_pert.yaml \
    --outdir runs/selector/relevo/desplegable/seed_$S
echo "[$(date +%T)] terminado"
