#!/bin/bash
# Alarma de sorpresa JEPA (experimento 02) para una semilla: AUC como detector y politica que aborta.
#   sbatch --array=0-9 --export=ALL,COND=F_pert_jepa experiments/02_monitor_seguridad/cluster/monitor.sbatch
#SBATCH --job-name=exp02
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=experiments/02_monitor_seguridad/resultados/seed_$S/$COND
mkdir -p "$OUT"
ST=runs/$COND/seed_$S/student_best.pt
uv run --no-sync python experiments/02_monitor_seguridad/sorpresa.py --student "$ST" \
    --config "configs/train_$COND.yaml" --levels 0 1 --out "$OUT" > "$OUT/sorpresa.log" 2>&1
uv run --no-sync python experiments/02_monitor_seguridad/abortar.py --student "$ST" \
    --config "configs/train_$COND.yaml" --level 1 --thresholds 0.02 0.05 0.1 0.2 --out "$OUT" > "$OUT/abortar.log" 2>&1
echo "[$(date +%T)] terminado"
