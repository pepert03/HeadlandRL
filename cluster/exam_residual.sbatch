#!/bin/bash
# Exam of the residual RL (or another model whose config plans in each scenario) at levels 0, 0.5 and 1, in parallel.
#   sbatch --array=0-9 --export=ALL,COND=E_res cluster/exam_residual.sbatch
# Output: runs/<COND>/seed_<S>/levels/level_<L>/exam_eval_set_v1/
#SBATCH --job-name=examres
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
D=runs/$COND/seed_$S
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "$D/best_model.zip" --config "configs/train_$COND.yaml" \
      --unmodeled-level $L --outdir "$D/levels/level_$L" --workers 16 > "$D/levels_$L.log" 2>&1
done
echo "[$(date +%T)] done"
