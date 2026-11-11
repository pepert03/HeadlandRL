#!/bin/bash
# Modelo del mundo (experiments/04): datos con E_pert y F_pert de la semilla de la tarea, 1 M pasos.
#   sbatch --array=0-3 cluster/mundo_datos.sbatch -> data/mundo/datos_seed<S>.npz
#SBATCH --job-name=mundodatos
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=17
#SBATCH --mem=24G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
uv run --no-sync python experiments/04_modelo_mundo_latente/recoger_datos.py --steps 1000000 --n-envs 16 --seed $S
