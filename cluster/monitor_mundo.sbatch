#!/bin/bash
# Experimento 02 con la alarma del modelo del mundo (experimento 04): AUC de choque (aviso 1 s antes),
# perturbacion e imposible, igual que la alarma JEPA y la fisica. Una semilla de F_pert por tarea.
#   sbatch --array=0-9 cluster/monitor_mundo.sbatch -> experiments/02_monitor_seguridad/resultados/seed_<S>/F_pert_mundo/
#SBATCH --job-name=monmundo
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export OMP_NUM_THREADS=1
S=${SLURM_ARRAY_TASK_ID:-0}
OUT=experiments/02_monitor_seguridad/resultados/seed_$S/F_pert_mundo
mkdir -p "$OUT"
uv run --no-sync python experiments/02_monitor_seguridad/sorpresa.py --student runs/F_pert/seed_$S/student_best.pt \
    --config configs/train_F_pert.yaml --monitor mundo --mundo runs/mundo/modelo.pt --h 10 --levels 0 1 \
    --out "$OUT" > "$OUT/sorpresa.log" 2>&1
echo "[$(date +%T)] terminado"
