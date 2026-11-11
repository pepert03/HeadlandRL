#!/bin/bash
# Reajuste sin etiquetas JEPA v2 de una semilla (array) en las tres perturbaciones del exp. 01.
#   sbatch --array=0-9 --export=ALL,COND=F_full_jepa2 experiments/08_jepa_cuello_botella/cluster/tta2.sbatch
#SBATCH --job-name=exp08tta
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=experiments/08_jepa_cuello_botella/resultados/seed_$S/$COND
mkdir -p "$OUT"
for P in "backlash_deg=3 delay_steps=3" "slip_long=0.25 understeer=0.2" "slope_bias_mps=0.2 deadband_mps=0.1"; do
  uv run --no-sync python experiments/08_jepa_cuello_botella/adaptar.py \
      --student "runs/$COND/seed_$S/student_best.pt" --config "configs/train_$COND.yaml" \
      --perturbation $P --seed "$S" --out "$OUT" >> "$OUT/tta2.log" 2>&1
done
echo "[$(date +%T)] terminado"
