#!/bin/bash
# Stop alarm: exam of F_pert with the setting in runs/world/stop.txt (choose_stop.py), levels 0/0.5/1.
#   sbatch --array=0-9 cluster/stop_exam.sbatch -> runs/world/stop_alarm/seed_<S>/level_<L>/
#SBATCH --job-name=paradaexam
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
read R H K < runs/world/stop.txt
if [[ $R == none ]]; then echo "no alarm meets the criterion on the library: no exam"; exit 0; fi
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --workers 16 --model "stop_alarm:runs/F_pert/seed_$S/student_best.pt:runs/world/model.pt:risk=$R:h=$H:patience=$K" \
      --outdir runs/world/stop_alarm/seed_$S/level_$L
done
echo "[$(date +%T)] done"
