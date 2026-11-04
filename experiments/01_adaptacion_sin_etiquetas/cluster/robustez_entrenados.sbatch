#!/bin/bash
#SBATCH --job-name=exp01rob2
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
# Experimento 01, segunda parte: robustez de los modelos ENTRENADOS con dinamica no
# modelada (D_pert, E_pert, E_lat y sus alumnos F_lat, F_lat_jepa). Mismas
# perturbaciones y escenarios que robustez.sbatch, asi que las tablas se comparan.
#   sbatch --array=0-9 --dependency=aftercorr:<D_pert>:<E_pert>:<F_lat>:<F_lat_jepa> .../robustez_entrenados.sbatch
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
uv run --no-sync python experiments/01_adaptacion_sin_etiquetas/evaluar_no_modelada.py \
    --models Dpert=runs/D_pert/seed_$S/best_model.zip Epert=runs/E_pert/seed_$S/best_model.zip \
             Elat=runs/E_lat/seed_$S/best_model.zip Flat=runs/F_lat/seed_$S/student_best.pt \
             Flatj=runs/F_lat_jepa/seed_$S/student_best.pt \
    --levels 0 0.5 1 --repeats 2 --regimes id ood_dynamics \
    --out experiments/01_adaptacion_sin_etiquetas/resultados/seed_$S/entrenados
