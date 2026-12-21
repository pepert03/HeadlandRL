#!/bin/bash
# Scenario library with many processes on one node.
#   sbatch --export=ALL,MODE=joint cluster/library.sbatch
# Oblique row end (experiment 13): angle drawn between -ANGLE and +ANGLE degrees
#   sbatch --export=ALL,MODE=joint,N=3000,SEED=3,ANGLE=35,NAME=joint_obl_v1 cluster/library.sbatch
# Long manoeuvres only (experiment 17): references with 4 or more segments
#   sbatch --time=04:00:00 --export=ALL,MODE=joint,N=9000,SEED=5,MIN_SEGMENTS=4,NAME=long_v1 cluster/library.sbatch
# Jumps of up to 6 lanes (experiment 23)
#   sbatch --time=04:00:00 --export=ALL,MODE=joint,N=2000,SEED=23,LANES=6,NAME=joint_c6_v1 cluster/library.sbatch
# Walls at 6 m and a bulb-turn guide path whenever it fits (experiment 37)
#   sbatch --time=06:00:00 --export=ALL,MODE=joint,N=2000,SEED=23,LANES=6,MARGIN=6,BULB=always,NAME=joint_c6_bulb_v1 cluster/library.sbatch
#SBATCH --job-name=library
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --output=runs/slurm/%x_%j.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
NAME=${NAME:-${MODE}_v1}
EXTRA=(--n "${N:-2000}" --out "data/libraries/$NAME.npz")
[[ -n "${ANGLE:-}" ]] && EXTRA+=(--end-angle-max "$ANGLE")
[[ -n "${SEED:-}" ]] && EXTRA+=(--seed "$SEED")
[[ -n "${MIN_SEGMENTS:-}" ]] && EXTRA+=(--min-segments "$MIN_SEGMENTS")
[[ -n "${LANES:-}" ]] && EXTRA+=(--lanes-max "$LANES")
[[ -n "${MARGIN:-}" ]] && EXTRA+=(--x-margin "$MARGIN")
[[ -n "${BULB:-}" ]] && EXTRA+=(--bulb "$BULB")
uv run --no-sync python -u scripts/build_scenario_library.py --mode "$MODE" \
    --workers "$SLURM_CPUS_PER_TASK" "${EXTRA[@]}" >> "data/libraries/$NAME.log" 2>&1
