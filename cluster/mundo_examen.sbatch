#!/bin/bash
# Escudo (experiments/04): examen de F_pert + escudo con el umbral de runs/mundo/umbral.txt (elegir_umbral.py), niveles 0/0,5/1.
#   sbatch --array=0-9 cluster/mundo_examen.sbatch -> runs/mundo/escudo/seed_<S>/nivel_<L>/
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
read R H < runs/mundo/umbral.txt
if [[ $R == 1.0 ]]; then echo "umbral 1.0: sin escudo, no hay nada que examinar"; exit 0; fi
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --workers 16 --model "escudo:runs/F_pert/seed_$S/student_best.pt:runs/mundo/modelo.pt:riesgo=$R:h=${H:-10}" \
      --outdir runs/mundo/escudo/seed_$S/nivel_$L
done
