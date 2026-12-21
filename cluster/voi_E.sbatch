#!/bin/bash
# How much the privileged information is worth: exam of E with the vehicle
# parameters (center_dyn) or all parameters (center_all) replaced by the centre of the
# training ranges. Bounds what step F can gain.
#   sbatch --array=0-4 --dependency=aftercorr:<E job> cluster/voi_E.sbatch
#SBATCH --job-name=voiE
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/E/seed_$SEED
for m in center_dyn center_all; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/best_model.zip" \
      --config configs/train_E.yaml --mu-mode "$m" > "$OUT/exam_$m.log" 2>&1
done
