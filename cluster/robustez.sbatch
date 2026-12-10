#!/bin/bash
# Examen de robustez (experiments/11_robustez): una condicion por tarea del array.
#   sbatch --array=0-7 cluster/robustez.sbatch
#   sbatch --array=0-3 --export=ALL,MODELOS="destilado",DESTILADO=runs/destilado/d256/iter_3/best_model.zip cluster/robustez.sbatch
#   sbatch --array=0-3 --export=ALL,MODELOS="alumno=F_pert_val",SEMILLA=3 cluster/robustez.sbatch
# 0 base, 1 sensores, 2 reservada, 3 ambas (el protocolo); 4 nivel0, 5 nivel1, 6 sensores2, 7 reservada05
# (secundarias). MODELOS por defecto: fpert clasico mejor.
#SBATCH --job-name=robustez
#SBATCH --partition=short
#SBATCH --time=05:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
CONDS=(base sensores reservada ambas nivel0 nivel1 sensores2 reservada05)
C=${CONDS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "[$(date +%T)] $C en $(hostname)"
bash experiments/11_robustez/examen.sh "$SLURM_CPUS_PER_TASK" "$C" "${MODELOS:-fpert clasico mejor}"
