#!/bin/bash
# Rollout (experiments/10_rollout): F_pert de la semilla de la tarea imagina antes de actuar.
#   sbatch --array=0-9 --export=ALL,NAME=todos,SPEC="maestros=todos" cluster/rollout.sbatch
#   -> runs/rollout/<NAME>/seed_<S>/nivel_<L>/   (LEVELS="0 0.5 1" y EVAL=examen por defecto)
#SBATCH --job-name=rollout
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1  # un hilo por proceso trabajador
S=${SLURM_ARRAY_TASK_ID:-0}
LEVELS=${LEVELS:-"0 0.5 1"}
EVAL=${EVAL:-data/eval/eval_set_v1.json}
RAIZ=${RAIZ:-runs/rollout}
for L in $LEVELS; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --eval-set $EVAL --workers $SLURM_CPUS_PER_TASK \
      --model "rollout:runs/F_pert/seed_$S/student_best.pt:$SPEC" --outdir $RAIZ/$NAME/seed_$S/nivel_$L
done
echo "[$(date +%T)] terminado"
