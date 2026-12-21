#!/bin/bash
# Shield (experiments/04): exam of F_pert + shield with the threshold in runs/world/threshold.txt (choose_threshold.py), levels 0/0.5/1.
#   sbatch --array=0-9 cluster/world_exam.sbatch -> runs/world/shield/seed_<S>/level_<L>/
#SBATCH --job-name=mundoexam
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
read R H < runs/world/threshold.txt
if [[ $R == 1.0 ]]; then echo "threshold 1.0: no shield, nothing to examine"; exit 0; fi
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --workers 16 --model "shield:runs/F_pert/seed_$S/student_best.pt:runs/world/model.pt:risk=$R:h=${H:-10}" \
      --outdir runs/world/shield/seed_$S/level_$L
done
