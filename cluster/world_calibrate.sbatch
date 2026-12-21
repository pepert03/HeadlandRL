#!/bin/bash
# Shield (experiments/04): F_pert of the task's seed + shield with several thresholds, on 400 scenarios
# from the TRAINING library at level 0.5. risk=1 means no shield. Optional: H (imagined horizon,
# 10 steps by default) and RISKS (list of thresholds); with H other than 10 the folder ends in _h<H>.
#   sbatch --array=0-2 cluster/world_calibrate.sbatch -> runs/world/calibration/risk_<x>/seed_<S>/
#SBATCH --job-name=mundocalib
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
H=${H:-10}
SUF=""
[[ $H != 10 ]] && SUF="_h$H"
for R in ${RISKS:-1.0 0.9 0.7 0.5 0.3}; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --eval-set data/eval/selector_lib_v1.json --workers 16 \
      --model "shield:runs/F_pert/seed_$S/student_best.pt:runs/world/model.pt:risk=$R:h=$H" \
      --outdir runs/world/calibration/risk_$R$SUF/seed_$S
done
