#!/bin/bash
# Should the vehicle the filter passes to the policies be clipped to the training ranges?
# The E_pert oracle scores 3.9 points lower with out-of-range vehicles if not clipped (17 Nov), and the best
# model passes the filter estimate unclipped. It only shows with out-of-range vehicles, which do not occur in the
# training library: it is tested on the 120 "OOD dynamics" and "OOD both" scenarios of the OLD exam
# (eval_set_v1), which is no longer used for final figures. If it improves, it is then confirmed on eval_set_v2.
#   bash experiments/11_robustness/filter_clipping.sh [processes]
set -u
cd "$(dirname "$0")/../.."
W=${1:-14}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R="all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E"
M="rollout:runs/F_pert/seed_0/student_best.pt:pool=$R:model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:manoeuvres=reverse23"
for V in no_clipping with_clipping; do
  OUT=runs/robustness/clipping_filter/$V
  [ -f "$OUT/exam_eval_set_v1_ood_vehicle/summary.json" ] && continue
  mkdir -p "$OUT"
  S=""; [ "$V" = with_clipping ] && S=":mu_clip=1"
  echo "[$(date +%T)] $V"
  ${UVRUN:-uv run} python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
    --eval-set data/eval/eval_set_v1_ood_vehicle.json --workers "$W" --alley-m 3 \
    --model "$M$S" --outdir "$OUT" > "$OUT/exam.log" 2>&1 || echo "  FAILED"
done
echo "[$(date +%T)] done"
