#!/bin/bash
# Stop alarm (experiments/04_latent_world_model/stop_alarm.py): F_pert of the task's seed with the
# alarm, on 400 scenarios from the TRAINING library at level 0.5, for a grid of settings.
#   sbatch --array=0-2 cluster/stop_calibrate.sbatch -> runs/world/stop_calib/r<x>_h<h>_p<k>/seed_<S>/
#SBATCH --job-name=paradacalib
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
mkdir -p runs/world/stop_calib/logs
for H in 3 5 10; do for R in 0.99 0.999 0.9999; do for K in 1 3; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --eval-set data/eval/selector_lib_v1.json --workers 16 \
      --model "stop_alarm:runs/F_pert/seed_$S/student_best.pt:runs/world/model.pt:risk=$R:h=$H:patience=$K" \
      --outdir runs/world/stop_calib/r${R}_h${H}_p${K}/seed_$S \
      > runs/world/stop_calib/logs/r${R}_h${H}_p${K}_seed_$S.log 2>&1
done; done; done
echo "[$(date +%T)] done"
