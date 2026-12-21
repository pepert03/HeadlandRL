#!/bin/bash
# Robustness exam (experiments/11_robustness): one condition per array task.
#   sbatch --array=0-7 cluster/robustness.sbatch
#   sbatch --array=0-3 --export=ALL,MODELS="distilled",DISTILLED=runs/distilled/d256/iter_3/best_model.zip cluster/robustness.sbatch
#   sbatch --array=0-3 --export=ALL,MODELS="student=F_pert_val",SEED=3 cluster/robustness.sbatch
# 0 base, 1 sensors (sensor noise), 2 held_out (held-out dynamics), 3 both (both) (the protocol); 4 level0, 5 level1,
# 6 sensors2, 7 held_out05 (secondary). Default MODELS: fpert classical best.
#SBATCH --job-name=robustness
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
CONDS=(base sensors held_out both level0 level1 sensors2 held_out05)
C=${CONDS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "[$(date +%T)] $C on $(hostname)"
bash experiments/11_robustness/exam.sh "$SLURM_CPUS_PER_TASK" "$C" "${MODELS:-fpert classical best}"
