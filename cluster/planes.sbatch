#!/bin/bash
# Planes con margen para la biblioteca de entrenamiento (RL residual, experiments/09_hibrido/planes_margen.py)
#   sbatch cluster/planes.sbatch   -> data/libraries/joint_v1_planes.npz
#SBATCH --job-name=planes
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
uv run --no-sync python experiments/09_hibrido/planes_margen.py --library data/libraries/joint_v1.npz --workers 64
