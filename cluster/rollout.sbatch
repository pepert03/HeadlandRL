#!/bin/bash
# Rollout (experiments/10_rollout): F_pert of the task's seed imagines before acting.
#   sbatch --array=0-9 --export=ALL,NAME=all,SPEC="pool=all" cluster/rollout.sbatch
#   -> runs/rollout/<NAME>/seed_<S>/level_<L>/   (LEVELS="0 0.5 1" and EVAL=exam by default)
#SBATCH --job-name=rollout
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # one thread per worker process
S=${SLURM_ARRAY_TASK_ID:-0}
LEVELS=${LEVELS:-"0 0.5 1"}
EVAL=${EVAL:-data/eval/eval_set_v1.json}
ROOT=${ROOT:-runs/rollout}
for L in $LEVELS; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --eval-set $EVAL --workers $SLURM_CPUS_PER_TASK \
      --model "rollout:runs/F_pert/seed_$S/student_best.pt:$SPEC" --outdir $ROOT/$NAME/seed_$S/level_$L
done
echo "[$(date +%T)] done"
