#!/bin/bash
# Una semilla por tarea del array: entrena y pasa el examen.
#   sbatch --array=1-4 --export=ALL,COND=B cluster/train.sbatch
# Opcional: TIMESTEPS=... (mas o menos pasos; con --resume continua un entrenamiento) y
# NO_EXAM=1 para saltarse el examen (pruebas cortas).
#SBATCH --job-name=headland
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/$COND/seed_$SEED
mkdir -p "$OUT"
echo "[$(date +%T)] $COND seed $SEED en $(hostname)"
EXTRA=()
[[ -n "${TIMESTEPS:-}" ]] && EXTRA=(--timesteps "$TIMESTEPS")
uv run --no-sync python scripts/train.py --config "configs/train_$COND.yaml" --seed "$SEED" \
    --n-envs 8 --vec-env subproc --resume "${EXTRA[@]}" >> "$OUT/train.log" 2>&1
if [[ -z "${NO_EXAM:-}" ]]; then
  uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/best_model.zip" \
      --config "configs/train_$COND.yaml" > "$OUT/exam.log" 2>&1
fi
echo "[$(date +%T)] terminado"
