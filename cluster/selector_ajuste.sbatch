#!/bin/bash
# Ajusta los selectores (experiments/09_hibrido/selector.py) con los datos de la biblioteca.
#SBATCH --job-name=selajuste
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
uv run --no-sync python experiments/09_hibrido/selector.py
