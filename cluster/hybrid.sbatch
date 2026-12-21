#!/bin/bash
# Hybrid solution (experiments/09_hybrid): exam of one seed at unmodelled-dynamics levels 0, 0.5 and 1.
# SPEC with SEED where the seed goes, e.g.:
#   sbatch --array=0-9 --export=ALL,NAME=oracle,CONFIG=configs/train_E_pert.yaml,SPEC="real:runs/E_pert/seed_SEED/best_model.zip" cluster/hybrid.sbatch
# Output: runs/hybrid/<NAME>/seed_<S>/level_<L>/exam_eval_set_v1/
#SBATCH --job-name=hybrid
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/hybrid/$NAME/seed_$S
mkdir -p "$OUT"
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "hybrid:${SPEC//SEED/$S}" --config "$CONFIG" \
      --unmodeled-level $L --outdir "$OUT/level_$L" --workers 16 > "$OUT/level_$L.log" 2>&1
done
echo "[$(date +%T)] done"
