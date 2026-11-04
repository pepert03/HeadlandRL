#!/bin/bash
# Experimento 01: reajuste sin etiquetas de F-JEPA ante tres perturbaciones fijas.
#   sbatch --array=0-9 --export=ALL,COND=F_lat_jepa,SUB=lat .../tta_cond.sbatch  (alumno y subcarpeta)
#SBATCH --job-name=exp01tta2
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
OUT=experiments/01_adaptacion_sin_etiquetas/resultados/seed_$S${SUB:+/$SUB}
for P in "slip_long=0.25 understeer=0.2" "backlash_deg=3 delay_steps=3" "slope_bias_mps=0.2 deadband_mps=0.1"; do
  uv run --no-sync python experiments/01_adaptacion_sin_etiquetas/adaptar_sin_etiquetas.py \
      --student runs/${COND:-F_jepa}/seed_$S/student_best.pt --config configs/train_${COND:-F_jepa}.yaml --perturbation $P \
      --episodes 40 --rounds 3 --regimes id ood_dynamics --seed $S --out $OUT
done
