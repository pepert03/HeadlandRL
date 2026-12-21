#!/bin/bash
# Label-free online identification (one seed): trains the physical predictor and compares the student
# alone with student + identification (physical with F_full; JEPA v2 with F_full_jepa2) under 5 conditions.
# prior 0.1 chosen on the validation perturbation (lag_speed_gain=1.0), which is not in the exam.
#   sbatch --array=0-9 experiments/08_jepa_bottleneck/cluster/online.sbatch
#SBATCH --job-name=exp08online
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=10
#SBATCH --mem=16G
#SBATCH --output=runs/slurm/%x_%A_%a.out
set -euo pipefail
cd "$STORE/HeadlandRL"
source cluster/env.sh
S=${SLURM_ARRAY_TASK_ID:-0}
X=experiments/08_jepa_bottleneck/online_identification.py
OUT=experiments/08_jepa_bottleneck/results/seed_$S/online
mkdir -p "$OUT"
uv run --no-sync python $X train_latent --seed $S > "$OUT/train_latent.log" 2>&1
CONDS=("--level 0" "--level 1" "--perturbation backlash_deg=3 delay_steps=3" \
       "--perturbation slip_long=0.25 understeer=0.2" "--perturbation slope_bias_mps=0.2 deadband_mps=0.1")
for C in "${CONDS[@]}"; do
  uv run --no-sync python $X examine --seed $S --predictor physical --prior 0.1 $C >> "$OUT/physical.log" 2>&1 &
  uv run --no-sync python $X examine --seed $S --predictor jepa2 --prior 0.1 \
      --student "runs/F_full_jepa2/seed_{seed}/student_best.pt" $C >> "$OUT/jepa2.log" 2>&1 &
done
wait
echo "[$(date +%T)] done"
