#!/bin/bash
#SBATCH --job-name=exp01rob3
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
# Experimento 01, tercera parte: alumnos de E_pert (F_pert, F_pert_jepa) y oraculo con
# extractores separados (E_lat_sep y sus alumnos F_lat_sep, F_lat_sep_jepa). Mismas
# perturbaciones y escenarios que robustez.sbatch, asi que las tablas se comparan.
#   sbatch --array=0-9 --dependency=aftercorr:<F_pert>:<F_pert_jepa>:<F_lat_sep>:<F_lat_sep_jepa> .../robustez_ronda3.sbatch
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
uv run --no-sync python experiments/01_adaptacion_sin_etiquetas/evaluar_no_modelada.py \
    --models Fpert=runs/F_pert/seed_$S/student_best.pt Fpertj=runs/F_pert_jepa/seed_$S/student_best.pt \
             Elats=runs/E_lat_sep/seed_$S/best_model.zip Flats=runs/F_lat_sep/seed_$S/student_best.pt \
             Flatsj=runs/F_lat_sep_jepa/seed_$S/student_best.pt \
    --levels 0 0.5 1 --repeats 2 --regimes id ood_dynamics \
    --out experiments/01_adaptacion_sin_etiquetas/resultados/seed_$S/ronda3
