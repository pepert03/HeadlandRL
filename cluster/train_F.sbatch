#!/bin/bash
# Paso F: una semilla por tarea del array; cada semilla imita a la misma semilla
# de E, asi que se encola con aftercorr (la tarea i espera a la tarea i de E):
#   sbatch --array=0-4 --dependency=aftercorr:<job de E> --export=ALL,COND=F cluster/train_F.sbatch
# Examen con la geometria del mapa y a ciegas.
#SBATCH --job-name=headlandF
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/$COND/seed_$SEED
mkdir -p "$OUT"
echo "[$(date +%T)] $COND seed $SEED en $(hostname)"
uv run --no-sync python scripts/train_F.py --config "configs/train_$COND.yaml" --seed "$SEED" \
    >> "$OUT/train.log" 2>&1
for g in map blind; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/student_best.pt" \
      --config "configs/train_$COND.yaml" --geometry "$g" > "$OUT/exam_$g.log" 2>&1
done
echo "[$(date +%T)] terminado"
