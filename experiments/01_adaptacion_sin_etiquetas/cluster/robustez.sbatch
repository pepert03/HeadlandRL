#!/bin/bash
# Experimento 01: robustez de E, F, F-JEPA y D ante dinamica no modelada (una semilla por tarea).
#   sbatch --array=0,2-9 experiments/01_adaptacion_sin_etiquetas/cluster/robustez.sbatch
#SBATCH --job-name=exp01rob
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
uv run --no-sync python experiments/01_adaptacion_sin_etiquetas/evaluar_no_modelada.py \
    --models E=runs/E/seed_$S/best_model.zip F=runs/F/seed_$S/student_best.pt \
             Fj=runs/F_jepa/seed_$S/student_best.pt D=runs/D/seed_$S/best_model.zip \
    --levels 0 0.5 1 --repeats 2 --regimes id ood_dynamics \
    --out experiments/01_adaptacion_sin_etiquetas/resultados/seed_$S
