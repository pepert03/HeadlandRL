#!/bin/bash
# Exam of a finished distillation: picks the iteration with the highest validation success (library) and runs it
# through the conditions of the robustness exam.
#   bash experiments/12_distillation/examine.sh <name> [processes] [conditions]
#   -> runs/robustness/destilado_<name>/<condition>/
set -eu
cd "$(dirname "$0")/../.."
N=${1:?name}
W=${2:-12}
CONDS=${3:-"base sensors held_out both level0 level1"}
BEST=$(${UVRUN:-uv run} python - "$N" <<'EOF'
import csv, glob, sys
def ok(f):
    r = [x for x in csv.DictReader(open(f)) if int(x["feasible"])]
    return sum(int(x["success"]) for x in r) / len(r)
fs = sorted(glob.glob(f"runs/distilled/{sys.argv[1]}/iter_*/validation/exam_selector_lib_v1/episodes.csv"))
for f in fs:
    print(f"{f}: {ok(f):.3f}", file=sys.stderr)
import os
d = max(fs, key=ok).replace("\\", "/").split("/validation/")[0] if fs else ""
print((d + ("/best_model.pt" if os.path.exists(d + "/best_model.pt") else "/best_model.zip")) if d else "")
EOF
)
[ -n "$BEST" ] || { echo "no validations in runs/distilled/$N"; exit 1; }
echo "[$(date +%T)] chosen network: $BEST"
echo "$BEST" > "runs/distilled/$N/chosen.txt"
# SUFFIX distinguishes exams of the same distillation with more iterations (e.g. _8it): without it, the existing results would be skipped
DISTILLED="$BEST" DISTILLED_NAME="destilado_$N${SUFFIX:-}" bash experiments/11_robustness/exam.sh "$W" "$CONDS" "distilled"
