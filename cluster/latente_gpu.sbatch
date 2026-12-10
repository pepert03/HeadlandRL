#!/bin/bash
# Experimento 21 con tarjeta grafica: el aprendiz en una A100 y los conductores en procesador.
#   sbatch --array=0-2 --export=ALL,ARGS="--tanda 2 --ancho 512 --raiz runs/latente21c --horas 5.3" cluster/latente_gpu.sbatch
# Usa el entorno aparte .venv_gpu (torch con CUDA); el .venv normal sigue con torch de procesador.
#SBATCH --job-name=lat21gpu
#SBATCH --partition=short
#SBATCH --time=05:30:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
echo "[$(date +%T)] $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
.venv_gpu/bin/python experiments/21_latente/entrenar.py --seed "${SLURM_ARRAY_TASK_ID:-0}" \
  --nucleos "$SLURM_CPUS_PER_TASK" --hilos 2 --dispositivo cuda ${ARGS:-}
echo "[$(date +%T)] terminado"
