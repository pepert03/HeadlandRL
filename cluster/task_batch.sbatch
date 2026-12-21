#!/bin/bash
# Batch of different tasks: array task i runs line i + 1 of $TASKS (one shell command per line).
#   sbatch --array=0-11 --export=ALL,TASKS=cluster/tasks/batch1.txt cluster/task_batch.sbatch
# In those lines, $W is the number of cores of the task and $UVRUN the cluster's "uv run".
#SBATCH --job-name=batch
#SBATCH --partition=short
#SBATCH --time=05:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
export W=$SLURM_CPUS_PER_TASK
LINE=$(sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p" "${TASKS:?TASKS is missing}")
echo "[$(date +%T)] $(hostname): $LINE"
eval "$LINE"
echo "[$(date +%T)] done"
