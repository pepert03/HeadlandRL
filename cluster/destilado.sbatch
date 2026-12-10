#!/bin/bash
# Destila el planificador en una sola red con DAgger (experiments/12_destilado/destilar.sh).
#   sbatch --export=ALL,NOMBRE=d256 cluster/destilado.sbatch
# Opcional: ITERS (4), EPISODIOS por iteracion (1500), ARCH (256x256; con "x", porque --export separa por
# comas). Con 32 nucleos, unos 20 min por iteracion de recogida. Si se corta, relanzar con el mismo NOMBRE:
# continua donde iba. Al terminar examina la mejor iteracion (experiments/12_destilado/examinar.sh).
#SBATCH --job-name=destilado
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
echo "[$(date +%T)] ${NOMBRE:?falta NOMBRE} en $(hostname)"
A=${ARCH:-256x256}
bash experiments/12_destilado/destilar.sh "$NOMBRE" "${ITERS:-4}" "${EPISODIOS:-1500}" "$SLURM_CPUS_PER_TASK" "${A//x/,}"
bash experiments/12_destilado/examinar.sh "$NOMBRE" "$SLURM_CPUS_PER_TASK"
