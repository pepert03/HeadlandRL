#!/bin/bash
# Local compute queue of 17-18 Nov 2026 (no VPN): robustness exam and distillation pilot, one after
# the other so as not to overload the machine. Waits until the v2 exam and the filter calibration with noise exist.
#   bash experiments/11_robustness/local_queue.sh [processes]
# Everything skips what is already done: it can be relaunched if interrupted.
set -u
cd "$(dirname "$0")/../.."
W=${1:-14}
CAL=runs/robustness_calib
until [ -f data/eval/eval_set_v2.json ] && [ -f $CAL/noise_sens1/exam_lib48/summary.json ]; do sleep 30; done

# Rule fixed in the README: sens=1 unless it completes fewer manoeuvres than sens=0 with noise (library)
SENS=$(uv run python - <<'EOF'
import csv
def ok(n):
    r = [x for x in csv.DictReader(open(f"runs/robustness_calib/{n}/exam_lib48/episodes.csv")) if int(x["feasible"])]
    return sum(int(x["success"]) for x in r) / len(r)
print(0 if ok("noise_sens1") < ok("noise_sens0") else 1)
EOF
)
echo "$SENS" > $CAL/sens.txt
echo "[$(date +%T)] sens=$SENS"
export SENS

# in order of how informative: the quick reference, the two extremes of the best model, the distillation
# pilot, the two intermediate conditions and, finally, the classical solution (it plans: it is slow)
bash experiments/11_robustness/exam.sh "$W" "base sensors held_out both" "fpert"
bash experiments/11_robustness/exam.sh "$W" "base both" "best"
bash experiments/12_distillation/distil.sh pilot 3 600 "$W"
bash experiments/11_robustness/exam.sh "$W" "sensors held_out" "best"
# the distilled network with the highest validation success, in the four conditions
BEST=$(uv run python - <<'EOF'
import csv, glob
def ok(f):
    r = [x for x in csv.DictReader(open(f)) if int(x["feasible"])]
    return sum(int(x["success"]) for x in r) / len(r)
fs = glob.glob("runs/distilled/pilot/iter_*/validation/exam_selector_lib_v1/episodes.csv")
print(max(fs, key=ok).replace("\\", "/").split("/validation/")[0] + "/best_model.zip" if fs else "")
EOF
)
if [ -n "$BEST" ]; then
  echo "[$(date +%T)] chosen distilled network: $BEST"
  DISTILLED="$BEST" bash experiments/11_robustness/exam.sh "$W" "base sensors held_out both" "distilled"
fi
bash experiments/11_robustness/exam.sh "$W" "base sensors held_out both" "classical"
echo "[$(date +%T)] queue finished"
