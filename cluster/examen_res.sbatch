#!/bin/bash
# Examen del RL residual (u otro modelo cuya config planifica en cada escenario) a nivel 0, 0.5 y 1, en paralelo.
#   sbatch --array=0-9 --export=ALL,COND=E_res cluster/examen_res.sbatch
# Salida: runs/<COND>/seed_<S>/niveles/nivel_<L>/exam_eval_set_v1/
#SBATCH --job-name=examres
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
D=runs/$COND/seed_$S
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --model "$D/best_model.zip" --config "configs/train_$COND.yaml" \
      --unmodeled-level $L --outdir "$D/niveles/nivel_$L" --workers 16 > "$D/niveles_$L.log" 2>&1
done
echo "[$(date +%T)] terminado"
