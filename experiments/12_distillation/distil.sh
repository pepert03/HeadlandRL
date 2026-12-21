#!/bin/bash
# Distils the planner into a single network with DAgger (experiment 12).
#   bash experiments/12_distillation/distil.sh <name> [iterations] [episodes per iteration] [processes] [layers]
#   -> runs/distilled/<name>/{data/iter_k.npz, iter_k/best_model.zip, iter_k/validation/}
# Iteration 0: the expert drives. Following iterations: the previous iteration's network drives with the
# expert in the shadow. Each network is trained with all the accumulated data and validated, on its own, on the 400
# calibration scenarios of the library (level 0.5). Skips what is already done: it can be relaunched if interrupted.
set -eu
cd "$(dirname "$0")/../.."
N=${1:?name}
ITERS=${2:-3}
EPIS=${3:-600}
W=${4:-12}
ARCH=${5:-256,256}
UVRUN=${UVRUN:-uv run}
S0=${SEED:-0}  # distillation seed: changes the drawn scenarios and the network initialisation
# MEM=1: network with memory (memory.py): sees the 32-step history and also learns the planner's mode
if [ "${MEM:-0}" = 1 ]; then EXT=pt; TRAIN_SCRIPT=train_mem.py; else EXT=zip; TRAIN_SCRIPT=train_latent.py; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=runs/distilled/$N
mkdir -p "$D/data"
for ((k = 0; k < ITERS; k++)); do
  if [ ! -f "$D/data/iter_$k.npz" ]; then
    echo "[$(date +%T)] iteration $k: collection"
    if [ "$k" = 0 ]; then
      $UVRUN python experiments/12_distillation/collect.py --episodes "$EPIS" --workers "$W" --seed "$((S0 * 100))" \
        --out "$D/data/iter_0.npz" >> "$D/collection.log" 2>&1
    else
      $UVRUN python experiments/12_distillation/collect.py --episodes "$EPIS" --workers "$W" --seed "$((S0 * 100 + k))" \
        --student-net "$D/iter_$((k - 1))/best_model.$EXT" --out "$D/data/iter_$k.npz" >> "$D/collection.log" 2>&1
    fi
    tail -1 "$D/collection.log"
  fi
  if [ ! -f "$D/iter_$k/best_model.$EXT" ]; then
    echo "[$(date +%T)] iteration $k: training"
    DATA_DIR=$(for ((j = 0; j <= k; j++)); do printf '%s ' "$D/data/iter_$j.npz"; done)
    # shellcheck disable=SC2086
    OMP_NUM_THREADS=4 $UVRUN python experiments/12_distillation/$TRAIN_SCRIPT --data $DATA_DIR --arch "$ARCH" --seed "$S0" \
      --out "$D/iter_$k/best_model.$EXT" >> "$D/training.log" 2>&1
    tail -1 "$D/training.log"
  fi
  if [ ! -f "$D/iter_$k/validation/exam_selector_lib_v1/summary.json" ]; then
    echo "[$(date +%T)] iteration $k: validation on the library"
    $UVRUN python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --eval-set data/eval/selector_lib_v1.json --workers "$W" --alley-m 3 \
      --model "distilled:$D/iter_$k/best_model.$EXT" --outdir "$D/iter_$k/validation" > "$D/iter_$k/validation.log" 2>&1
    grep "In distribution" "$D/iter_$k/validation.log" | head -1
  fi
done
echo "[$(date +%T)] done"
