#!/bin/bash
# Data for the hybrid's selector (experiments/09_hybrid): E_pert and F_pert of one seed and (in
# task 0) the classical planner with real and nominal vehicle, on 400 scenarios from the TRAINING library.
#   sbatch --array=0-9 cluster/selector_data.sbatch   -> runs/selector/<model>/seed_<S>/exam_selector_lib_v1/
#SBATCH --job-name=selector
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
EV=data/eval/selector_lib_v1.json
run() { uv run --no-sync python scripts/evaluate_regimes.py --eval-set $EV --workers 16 "$@"; }
run --model runs/E_pert/seed_$S/best_model.zip --config configs/train_E_pert.yaml --outdir runs/selector/E_pert/seed_$S
run --model runs/F_pert/seed_$S/student_best.pt --geometry map --config configs/train_F_pert.yaml --outdir runs/selector/F_pert/seed_$S
if [[ $S == 0 ]]; then
  run --model classical:real --config configs/train_D.yaml --outdir runs/selector/classical_true
  run --model classical:nominal --config configs/train_D.yaml --outdir runs/selector/classical_nominal
fi
echo "[$(date +%T)] done"
