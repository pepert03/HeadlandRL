#!/bin/bash
# One seed per array task: trains and runs the exam.
#   sbatch --array=1-4 --export=ALL,COND=B cluster/train.sbatch
# Optional: TIMESTEPS=... (more or fewer steps; with --resume it continues a training run),
# NO_EXAM=1 to skip the exam (short tests) and N_ENVS=n simulators at once (8 by default; with more,
# also request --cpus-per-task=n+1, e.g. experiment 14: --cpus-per-task=33 ... N_ENVS=32).
#SBATCH --job-name=headland
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/$COND/seed_$SEED
mkdir -p "$OUT"
echo "[$(date +%T)] $COND seed $SEED on $(hostname)"
EXTRA=()
[[ -n "${TIMESTEPS:-}" ]] && EXTRA=(--timesteps "$TIMESTEPS")
uv run --no-sync python scripts/train.py --config "configs/train_$COND.yaml" --seed "$SEED" \
    --n-envs "${N_ENVS:-8}" --vec-env subproc --resume "${EXTRA[@]}" >> "$OUT/train.log" 2>&1
if [[ -z "${NO_EXAM:-}" ]]; then
  uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/best_model.zip" \
      --config "configs/train_$COND.yaml" > "$OUT/exam.log" 2>&1
fi
echo "[$(date +%T)] done"
