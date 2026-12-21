#!/bin/bash
# Experiment 01: robustness of E, F, F-JEPA and D to unmodelled dynamics (one seed per task).
#   sbatch --array=0,2-9 experiments/01_label_free_adaptation/cluster/robustness.sbatch
#SBATCH --job-name=exp01rob
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"; source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID}
uv run --no-sync python experiments/01_label_free_adaptation/evaluate_unmodelled.py \
    --models E=runs/E/seed_$S/best_model.zip F=runs/F/seed_$S/student_best.pt \
             Fj=runs/F_jepa/seed_$S/student_best.pt D=runs/D/seed_$S/best_model.zip \
    --levels 0 0.5 1 --repeats 2 --regimes id ood_dynamics \
    --out experiments/01_label_free_adaptation/results/seed_$S
