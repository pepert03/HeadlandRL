#!/bin/bash
# Biblioteca de escenarios con muchos procesos en un nodo.
#   sbatch --export=ALL,MODE=joint cluster/library.sbatch
#SBATCH --job-name=biblioteca
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
uv run --no-sync python -u scripts/build_scenario_library.py --mode "$MODE" --n 2000 \
    --workers "$SLURM_CPUS_PER_TASK" >> "data/libraries/${MODE}_v1.log" 2>&1
