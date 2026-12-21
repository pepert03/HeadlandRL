#!/bin/bash
# A-RMA: fine-tunes the oracle on its student's estimates and runs the exam on it (unmodelled-dynamics
# levels 0, 0.5 and 1) with that seed's resolved configuration.
#   sbatch --array=0-9 --export=ALL,COND=E_pert_arma cluster/arma.sbatch
#SBATCH --job-name=arma
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=9
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=runs/$COND/seed_$S
mkdir -p "$OUT"
uv run --no-sync python scripts/train.py --config "configs/train_$COND.yaml" --seed "$S" \
    --n-envs 8 --vec-env subproc --resume >> "$OUT/train.log" 2>&1
uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/best_model.zip" --config "$OUT/config.yaml" \
    --workers 8 > "$OUT/exam.log" 2>&1
for L in 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "$OUT/best_model.zip" --config "$OUT/config.yaml" \
      --unmodeled-level $L --outdir "$OUT/levels/level_$L" --workers 8 > "$OUT/levels_$L.log" 2>&1
done
echo "[$(date +%T)] done"
