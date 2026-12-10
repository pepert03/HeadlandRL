#!/bin/bash
# Examen de una destilacion terminada: elige la iteracion con mas exito en la validacion (biblioteca) y la pasa
# por las condiciones del examen de robustez.
#   bash experiments/12_destilado/examinar.sh <nombre> [procesos] [condiciones]
#   -> runs/robustez/destilado_<nombre>/<condicion>/
set -eu
cd "$(dirname "$0")/../.."
N=${1:?nombre}
W=${2:-12}
CONDS=${3:-"base sensores reservada ambas nivel0 nivel1"}
MEJOR=$(${UVRUN:-uv run} python - "$N" <<'EOF'
import csv, glob, sys
def ok(f):
    r = [x for x in csv.DictReader(open(f)) if int(x["feasible"])]
    return sum(int(x["success"]) for x in r) / len(r)
fs = sorted(glob.glob(f"runs/destilado/{sys.argv[1]}/iter_*/validacion/exam_selector_lib_v1/episodes.csv"))
for f in fs:
    print(f"{f}: {ok(f):.3f}", file=sys.stderr)
import os
d = max(fs, key=ok).replace("\\", "/").split("/validacion/")[0] if fs else ""
print((d + ("/best_model.pt" if os.path.exists(d + "/best_model.pt") else "/best_model.zip")) if d else "")
EOF
)
[ -n "$MEJOR" ] || { echo "sin validaciones en runs/destilado/$N"; exit 1; }
echo "[$(date +%T)] red elegida: $MEJOR"
echo "$MEJOR" > "runs/destilado/$N/elegida.txt"
# SUFIJO distingue examenes de la misma destilacion con mas iteraciones (p. ej. _8it): sin el, se saltaria lo ya hecho
DESTILADO="$MEJOR" NOMBRE_DESTILADO="destilado_$N${SUFIJO:-}" bash experiments/11_robustez/examen.sh "$W" "$CONDS" "destilado"
