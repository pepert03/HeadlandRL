#!/bin/bash
# Cola de calculo en local del 17-18 nov 2026 (sin VPN): examen de robustez y piloto del destilado, uno detras
# de otro para no saturar el equipo. Espera a que existan el examen v2 y la calibracion del filtro con ruido.
#   bash experiments/11_robustez/cola_local.sh [procesos]
# Todo salta lo ya hecho: se puede relanzar si se corta.
set -u
cd "$(dirname "$0")/../.."
W=${1:-14}
CAL=runs/robustez_calib
until [ -f data/eval/eval_set_v2.json ] && [ -f $CAL/ruido_sens1/exam_lib48/summary.json ]; do sleep 30; done

# Regla fijada en el README: sens=1 salvo que complete menos maniobras que sens=0 con ruido (biblioteca)
SENS=$(uv run python - <<'EOF'
import csv
def ok(n):
    r = [x for x in csv.DictReader(open(f"runs/robustez_calib/{n}/exam_lib48/episodes.csv")) if int(x["feasible"])]
    return sum(int(x["success"]) for x in r) / len(r)
print(0 if ok("ruido_sens1") < ok("ruido_sens0") else 1)
EOF
)
echo "$SENS" > $CAL/sens.txt
echo "[$(date +%T)] sens=$SENS"
export SENS

# por orden de lo que mas informa: la referencia rapida, los dos extremos del mejor modelo, el piloto del
# destilado, las dos condiciones intermedias y, al final, la solucion clasica (planifica: es lenta)
bash experiments/11_robustez/examen.sh "$W" "base sensores reservada ambas" "fpert"
bash experiments/11_robustez/examen.sh "$W" "base ambas" "mejor"
bash experiments/12_destilado/destilar.sh piloto 3 600 "$W"
bash experiments/11_robustez/examen.sh "$W" "sensores reservada" "mejor"
# la red destilada con mas exito en la validacion, en las cuatro condiciones
MEJOR=$(uv run python - <<'EOF'
import csv, glob
def ok(f):
    r = [x for x in csv.DictReader(open(f)) if int(x["feasible"])]
    return sum(int(x["success"]) for x in r) / len(r)
fs = glob.glob("runs/destilado/piloto/iter_*/validacion/exam_selector_lib_v1/episodes.csv")
print(max(fs, key=ok).replace("\\", "/").split("/validacion/")[0] + "/best_model.zip" if fs else "")
EOF
)
if [ -n "$MEJOR" ]; then
  echo "[$(date +%T)] red destilada elegida: $MEJOR"
  DESTILADO="$MEJOR" bash experiments/11_robustez/examen.sh "$W" "base sensores reservada ambas" "destilado"
fi
bash experiments/11_robustez/examen.sh "$W" "base sensores reservada ambas" "clasico"
echo "[$(date +%T)] cola terminada"
