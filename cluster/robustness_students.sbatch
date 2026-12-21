#!/bin/bash
# Robustness exam of step-F students, one seed per array task (they are fast: they do not plan).
#   sbatch --array=0-9 --export=ALL,STUDENTS="F_pert F_pert_val" cluster/robustness_students.sbatch
#   -> runs/robustness/students/<condition>/seed_<S>/<base|sensors|...>/
#SBATCH --job-name=robalum
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
export SEED=${SLURM_ARRAY_TASK_ID:-0}
M=""
for A in ${STUDENTS:?STUDENTS is missing}; do
  [ -f "runs/$A/seed_$SEED/student_best.pt" ] && M="$M student=$A" || echo "no student in runs/$A/seed_$SEED"
done
bash experiments/11_robustness/exam.sh "$SLURM_CPUS_PER_TASK" "${CONDS:-base sensors held_out both level0 level1}" "$M"
