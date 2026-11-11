#!/bin/bash
# Alarma de parada: examen de F_pert con el ajuste de runs/mundo/parada.txt (elegir_parada.py), niveles 0/0,5/1.
#   sbatch --array=0-9 cluster/parada_examen.sbatch -> runs/mundo/parada/seed_<S>/nivel_<L>/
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
read R H K < runs/mundo/parada.txt
if [[ $R == ninguna ]]; then echo "ninguna alarma cumple en la biblioteca: no hay examen"; exit 0; fi
for L in 0 0.5 1; do
  uv run --no-sync python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level $L \
      --workers 16 --model "parada:runs/F_pert/seed_$S/student_best.pt:runs/mundo/modelo.pt:riesgo=$R:h=$H:paciencia=$K" \
      --outdir runs/mundo/parada/seed_$S/nivel_$L
done
echo "[$(date +%T)] terminado"
