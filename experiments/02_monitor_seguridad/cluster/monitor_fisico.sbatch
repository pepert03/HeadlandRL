#!/bin/bash
# Alarma por prediccion del movimiento real (predictor fisico del experimento 08) para una semilla:
# AUC como detector y politica que aborta. Mismo conductor y escenarios que monitor.sbatch (JEPA).
#   sbatch --array=0-9 --export=ALL,COND=F_pert_jepa,UMBRALES="..." experiments/02_monitor_seguridad/cluster/monitor_fisico.sbatch
#SBATCH --job-name=exp02fis
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=experiments/02_monitor_seguridad/resultados/seed_$S/${COND}_fisico
mkdir -p "$OUT"
ST=runs/$COND/seed_$S/student_best.pt
PH=runs/F_full/seed_$S/predictor_fisico.pt
uv run --no-sync python experiments/02_monitor_seguridad/sorpresa.py --student "$ST" --monitor fisico --phys "$PH" \
    --config "configs/train_$COND.yaml" --levels 0 1 --out "$OUT" > "$OUT/sorpresa.log" 2>&1
# sin UMBRALES solo se mide el AUC (los umbrales se eligen despues con la distribucion de la senal)
[[ -z "${UMBRALES:-}" ]] && { echo "[$(date +%T)] solo AUC"; exit 0; }
uv run --no-sync python experiments/02_monitor_seguridad/abortar.py --student "$ST" --monitor fisico --phys "$PH" \
    --config "configs/train_$COND.yaml" --level 1 --thresholds $UMBRALES --out "$OUT" > "$OUT/abortar.log" 2>&1
echo "[$(date +%T)] terminado"
