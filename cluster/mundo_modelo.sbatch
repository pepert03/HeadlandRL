#!/bin/bash
# Modelo del mundo (experiments/04): entrenamiento con los datos de las 4 semillas -> runs/mundo/modelo.pt
#SBATCH --job-name=mundomodelo
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
uv run --no-sync python experiments/04_modelo_mundo_latente/entrenar_modelo.py --data data/mundo/datos_seed*.npz \
    --steps 30000 --threads 4 --max-hours 5.6 --out runs/mundo/modelo.pt
