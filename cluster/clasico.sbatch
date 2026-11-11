#!/bin/bash
# Linea base clasica (Hybrid A* + seguidor) en el examen, con dinamica no modelada de nivel LEVEL.
# Es determinista: una sola ejecucion por variante (VEH=real usa el vehiculo real, nominal el Twizy).
#   sbatch --export=ALL,VEH=real,LEVEL=0 cluster/clasico.sbatch
#SBATCH --job-name=clasico
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
OUT=runs/clasico_$VEH/nivel_$LEVEL
mkdir -p "$OUT"
echo "[$(date +%T)] clasico $VEH nivel $LEVEL en $(hostname)"
uv run --no-sync python scripts/evaluate_regimes.py --model "clasico:$VEH" --config configs/train_D.yaml \
    --unmodeled-level "$LEVEL" --outdir "$OUT" --workers 16 > "$OUT/exam.log" 2>&1
echo "[$(date +%T)] terminado"
