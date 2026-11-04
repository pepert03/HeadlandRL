#!/bin/bash
# Experimento 01 (control): F-JEPA entrenado con dinamica no modelada (nivel 0.5) y su examen de robustez.
#   sbatch --array=0,2-9 experiments/01_adaptacion_sin_etiquetas/cluster/entrenar_pert.sbatch
#SBATCH --job-name=exp01pert
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
CFG=experiments/01_adaptacion_sin_etiquetas/config_F_jepa_pert.yaml
mkdir -p runs/F_jepa_pert/seed_$S
uv run --no-sync python scripts/train_F.py --config $CFG --seed $S >> runs/F_jepa_pert/seed_$S/train.log 2>&1
uv run --no-sync python experiments/01_adaptacion_sin_etiquetas/evaluar_no_modelada.py \
    --models Fjpert:$CFG=runs/F_jepa_pert/seed_$S/student_best.pt \
    --levels 0 0.5 1 --repeats 2 --regimes id ood_dynamics \
    --out experiments/01_adaptacion_sin_etiquetas/resultados/seed_$S/pert
