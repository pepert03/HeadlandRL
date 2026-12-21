#!/bin/bash
# Exam of one seed with unmodelled dynamics at levels 0, 0.5 and 1, for several models.
# MODELS: space-separated list of NAME (condition in runs/); .pt models are examined with
# the map geometry. Output: runs/<NAME>/seed_<S>/levels/level_<L>/exam_eval_set_v1/
#   sbatch --array=0-9 --export=ALL,MODELS="E_full F_full F_full_jepa2" cluster/exam_levels.sbatch
#SBATCH --job-name=levels
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
for M in $MODELS; do
  D=runs/$M/seed_$S
  if [[ -f "$D/student_best.pt" ]]; then ARGS=(--model "$D/student_best.pt" --geometry map); else ARGS=(--model "$D/best_model.zip"); fi
  for L in 0 0.5 1; do
    uv run --no-sync python scripts/evaluate_regimes.py "${ARGS[@]}" --config "configs/train_$M.yaml" \
        --unmodeled-level $L --outdir "$D/levels/level_$L" --workers 8 > "$D/levels_$L.log" 2>&1
  done
done
echo "[$(date +%T)] done"
