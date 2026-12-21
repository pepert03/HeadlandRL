#!/bin/bash
# Distils the planner into a single network with DAgger (experiments/12_distillation/distil.sh).
#   sbatch --export=ALL,NAME=d256 cluster/distill.sbatch
# Optional: ITERS (4), EPISODES per iteration (1500), ARCH (256x256; with "x", because --export splits on
# commas). With 32 cores, about 20 min per collection iteration. If interrupted, relaunch with the same NAME:
# it resumes where it stopped. When finished it runs the exam on the best iteration (experiments/12_distillation/examine.sh).
#SBATCH --job-name=distilled
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
export UVRUN="uv run --no-sync"
echo "[$(date +%T)] ${NAME:?NAME is missing} on $(hostname)"
A=${ARCH:-256x256}
bash experiments/12_distillation/distil.sh "$NAME" "${ITERS:-4}" "${EPISODES:-1500}" "$SLURM_CPUS_PER_TASK" "${A//x/,}"
bash experiments/12_distillation/examine.sh "$NAME" "$SLURM_CPUS_PER_TASK"
