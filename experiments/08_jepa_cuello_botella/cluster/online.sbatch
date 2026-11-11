#!/bin/bash
# Identificacion online sin etiquetas (una semilla): entrena el predictor fisico y compara alumno
# solo frente a alumno + identificacion (fisica con F_full; JEPA v2 con F_full_jepa2) en 5 condiciones.
# prior 0.1 elegido en la perturbacion de validacion (lag_speed_gain=1.0), que no esta en el examen.
#   sbatch --array=0-9 experiments/08_jepa_cuello_botella/cluster/online.sbatch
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
X=experiments/08_jepa_cuello_botella/identificacion_online.py
OUT=experiments/08_jepa_cuello_botella/resultados/seed_$S/online
mkdir -p "$OUT"
uv run --no-sync python $X entrenar --seed $S > "$OUT/entrenar.log" 2>&1
CONDS=("--level 0" "--level 1" "--perturbation backlash_deg=3 delay_steps=3" \
       "--perturbation slip_long=0.25 understeer=0.2" "--perturbation slope_bias_mps=0.2 deadband_mps=0.1")
for C in "${CONDS[@]}"; do
  uv run --no-sync python $X examinar --seed $S --predictor fisico --prior 0.1 $C >> "$OUT/fisico.log" 2>&1 &
  uv run --no-sync python $X examinar --seed $S --predictor jepa2 --prior 0.1 \
      --student "runs/F_full_jepa2/seed_{seed}/student_best.pt" $C >> "$OUT/jepa2.log" 2>&1 &
done
wait
echo "[$(date +%T)] terminado"
