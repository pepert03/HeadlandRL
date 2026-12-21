#!/bin/bash
# Plans with margin for the training library (residual RL, experiments/09_hybrid/plan_margins.py)
#   sbatch cluster/plans.sbatch   -> data/libraries/joint_v1_plans.npz
#SBATCH --job-name=plans
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
uv run --no-sync python experiments/09_hybrid/plan_margins.py --library data/libraries/joint_v1.npz --workers 64
