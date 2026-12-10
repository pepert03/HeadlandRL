#!/bin/bash
# Biblioteca de escenarios con muchos procesos en un nodo.
#   sbatch --export=ALL,MODE=joint cluster/library.sbatch
# Fin de calle oblicuo (experimento 13): angulo sorteado entre -ANGULO y +ANGULO grados
#   sbatch --export=ALL,MODE=joint,N=3000,SEMILLA=3,ANGULO=35,NOMBRE=joint_obl_v1 cluster/library.sbatch
# Solo maniobras largas (experimento 17): referencias de 4 tramos o mas
#   sbatch --time=04:00:00 --export=ALL,MODE=joint,N=9000,SEMILLA=5,MIN_TRAMOS=4,NOMBRE=largas_v1 cluster/library.sbatch
# Saltos de hasta 6 calles (experimento 23)
#   sbatch --time=04:00:00 --export=ALL,MODE=joint,N=2000,SEMILLA=23,CALLES=6,NOMBRE=joint_c6_v1 cluster/library.sbatch
#SBATCH --job-name=biblioteca
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
NOMBRE=${NOMBRE:-${MODE}_v1}
EXTRA=(--n "${N:-2000}" --out "data/libraries/$NOMBRE.npz")
[[ -n "${ANGULO:-}" ]] && EXTRA+=(--angulo-max "$ANGULO")
[[ -n "${SEMILLA:-}" ]] && EXTRA+=(--seed "$SEMILLA")
[[ -n "${MIN_TRAMOS:-}" ]] && EXTRA+=(--min-segments "$MIN_TRAMOS")
[[ -n "${CALLES:-}" ]] && EXTRA+=(--calles-max "$CALLES")
uv run --no-sync python -u scripts/build_scenario_library.py --mode "$MODE" \
    --workers "$SLURM_CPUS_PER_TASK" "${EXTRA[@]}" >> "data/libraries/$NOMBRE.log" 2>&1
