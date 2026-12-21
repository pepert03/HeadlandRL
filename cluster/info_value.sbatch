#!/bin/bash
# Value of privileged information: runs the exam on the oracle with the true mu and with the dynamics at the
# centre of the range (average vehicle). If it barely changes, improving the estimate cannot help.
#   sbatch --array=0-9 --export=ALL,MODELS="E_pert E_full" cluster/info_value.sbatch
# Output: runs/<M>/seed_<S>/mu_center_dyn/exam_eval_set_v1/
#SBATCH --job-name=valorinfo
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
for M in $MODELS; do
  D=runs/$M/seed_$S
  uv run --no-sync python scripts/evaluate_regimes.py --model "$D/best_model.zip" --config "configs/train_$M.yaml" \
      --mu-mode center_dyn --workers 8 > "$D/info_value.log" 2>&1
done
echo "[$(date +%T)] done"
