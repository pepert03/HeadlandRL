#!/bin/bash
# Examen de robustez de alumnos del paso F, una semilla por tarea del array (son rapidos: no planifican).
#   sbatch --array=0-9 --export=ALL,ALUMNOS="F_pert F_pert_val" cluster/robustez_alumnos.sbatch
#   -> runs/robustez/alumnos/<condicion>/seed_<S>/<base|sensores|...>/
#SBATCH --job-name=robalum
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
export SEMILLA=${SLURM_ARRAY_TASK_ID:-0}
M=""
for A in ${ALUMNOS:?falta ALUMNOS}; do
  [ -f "runs/$A/seed_$SEMILLA/student_best.pt" ] && M="$M alumno=$A" || echo "sin alumno runs/$A/seed_$SEMILLA"
done
bash experiments/11_robustez/examen.sh "$SLURM_CPUS_PER_TASK" "${CONDS:-base sensores reservada ambas nivel0 nivel1}" "$M"
