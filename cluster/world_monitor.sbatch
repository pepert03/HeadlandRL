#!/bin/bash
# Experiment 02 with the world-model alarm (experiment 04): AUC for collision (1 s warning),
# perturbation and impossible, like the JEPA and physics alarms. One F_pert seed per task.
#   sbatch --array=0-9 cluster/world_monitor.sbatch -> experiments/02_safety_monitor/results/seed_<S>/F_pert_world/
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
OUT=experiments/02_safety_monitor/results/seed_$S/F_pert_world
mkdir -p "$OUT"
uv run --no-sync python experiments/02_safety_monitor/surprise.py --student runs/F_pert/seed_$S/student_best.pt \
    --config configs/train_F_pert.yaml --monitor world --world runs/world/model.pt --h 10 --levels 0 1 \
    --out "$OUT" > "$OUT/surprise.log" 2>&1
echo "[$(date +%T)] done"
