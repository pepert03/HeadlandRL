#!/bin/bash
# Hybrid selector (experiments/09_hybrid): success of the HANDOVER (classical + handover when stuck) on the 400
# library scenarios, level 0 like the rest of the selector data. One seed per task.
#   sbatch --array=0-9 cluster/selector_handover.sbatch -> runs/selector/handover/{oracle,deployable}/seed_<S>/
#SBATCH --job-name=selrelevo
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
run --model "hybrid:real:runs/E_pert/seed_$S/best_model.zip" --config configs/train_E_pert.yaml \
    --outdir runs/selector/handover/oracle/seed_$S
run --model "hybrid:nominal:runs/F_pert/seed_$S/student_best.pt" --config configs/train_F_pert.yaml \
    --outdir runs/selector/handover/deployable/seed_$S
echo "[$(date +%T)] done"
