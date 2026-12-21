#!/bin/bash
# Alarm based on predicting the real motion (physical predictor of experiment 08) for one seed:
# AUC as a detector and a policy that aborts. Same driver and scenarios as monitor.sbatch (JEPA).
#   sbatch --array=0-9 --export=ALL,COND=F_pert_jepa,UMBRALES="..." experiments/02_safety_monitor/cluster/monitor_physical.sbatch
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
OUT=experiments/02_safety_monitor/results/seed_$S/${COND}_physical
mkdir -p "$OUT"
ST=runs/$COND/seed_$S/student_best.pt
PH=runs/F_full/seed_$S/physical_predictor.pt
uv run --no-sync python experiments/02_safety_monitor/surprise.py --student "$ST" --monitor physical --phys "$PH" \
    --config "configs/train_$COND.yaml" --levels 0 1 --out "$OUT" > "$OUT/surprise.log" 2>&1
# without UMBRALES only the AUC is measured (thresholds are chosen afterwards from the signal distribution)
[[ -z "${UMBRALES:-}" ]] && { echo "[$(date +%T)] AUC only"; exit 0; }
uv run --no-sync python experiments/02_safety_monitor/abort.py --student "$ST" --monitor physical --phys "$PH" \
    --config "configs/train_$COND.yaml" --level 1 --thresholds $UMBRALES --out "$OUT" > "$OUT/abort.log" 2>&1
echo "[$(date +%T)] done"
