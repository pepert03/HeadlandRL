#!/bin/bash
# Lote de tareas distintas: la tarea i del array ejecuta la linea i + 1 de $TAREAS (un comando de shell cada linea).
#   sbatch --array=0-11 --export=ALL,TAREAS=cluster/tareas/tanda1.txt cluster/lote.sbatch
# En las lineas, $W son los nucleos de la tarea y $UVRUN el "uv run" del cluster.
#SBATCH --job-name=lote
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
LINEA=$(sed -n "$((${SLURM_ARRAY_TASK_ID:-0} + 1))p" "${TAREAS:?falta TAREAS}")
echo "[$(date +%T)] $(hostname): $LINEA"
eval "$LINEA"
echo "[$(date +%T)] terminado"
