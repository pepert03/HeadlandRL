#!/bin/bash
# Destila el planificador en una sola red con DAgger (experimento 12).
#   bash experiments/12_destilado/destilar.sh <nombre> [iteraciones] [episodios por iteracion] [procesos] [capas]
#   -> runs/destilado/<nombre>/{datos/iter_k.npz, iter_k/best_model.zip, iter_k/validacion/}
# Iteracion 0: conduce el experto. Iteraciones siguientes: conduce la red de la iteracion anterior con el
# experto en la sombra. Cada red se entrena con todos los datos acumulados y se valida, ella sola, en los 400
# escenarios de calibracion de la biblioteca (nivel 0,5). Salta lo ya hecho: se puede relanzar si se corta.
set -eu
cd "$(dirname "$0")/../.."
N=${1:?nombre}
ITERS=${2:-3}
EPIS=${3:-600}
W=${4:-12}
ARCH=${5:-256,256}
UVRUN=${UVRUN:-uv run}
S0=${SEMILLA:-0}  # semilla de la destilacion: cambia los escenarios sorteados y el arranque de la red
# MEM=1: red con memoria (memoria.py): ve el historial de 32 pasos y aprende tambien el modo del planificador
if [ "${MEM:-0}" = 1 ]; then EXT=pt; ENTRENAR=entrenar_mem.py; else EXT=zip; ENTRENAR=entrenar.py; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=runs/destilado/$N
mkdir -p "$D/datos"
for ((k = 0; k < ITERS; k++)); do
  if [ ! -f "$D/datos/iter_$k.npz" ]; then
    echo "[$(date +%T)] iteracion $k: recogida"
    if [ "$k" = 0 ]; then
      $UVRUN python experiments/12_destilado/recoger.py --episodios "$EPIS" --workers "$W" --semilla "$((S0 * 100))" \
        --out "$D/datos/iter_0.npz" >> "$D/recogida.log" 2>&1
    else
      $UVRUN python experiments/12_destilado/recoger.py --episodios "$EPIS" --workers "$W" --semilla "$((S0 * 100 + k))" \
        --alumno "$D/iter_$((k - 1))/best_model.$EXT" --out "$D/datos/iter_$k.npz" >> "$D/recogida.log" 2>&1
    fi
    tail -1 "$D/recogida.log"
  fi
  if [ ! -f "$D/iter_$k/best_model.$EXT" ]; then
    echo "[$(date +%T)] iteracion $k: entrenamiento"
    DATOS=$(for ((j = 0; j <= k; j++)); do printf '%s ' "$D/datos/iter_$j.npz"; done)
    # shellcheck disable=SC2086
    OMP_NUM_THREADS=4 $UVRUN python experiments/12_destilado/$ENTRENAR --datos $DATOS --arch "$ARCH" --semilla "$S0" \
      --out "$D/iter_$k/best_model.$EXT" >> "$D/entrenamiento.log" 2>&1
    tail -1 "$D/entrenamiento.log"
  fi
  if [ ! -f "$D/iter_$k/validacion/exam_selector_lib_v1/summary.json" ]; then
    echo "[$(date +%T)] iteracion $k: validacion en la biblioteca"
    $UVRUN python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --eval-set data/eval/selector_lib_v1.json --workers "$W" --calle 3 \
      --model "destilado:$D/iter_$k/best_model.$EXT" --outdir "$D/iter_$k/validacion" > "$D/iter_$k/validacion.log" 2>&1
    grep "Dentro de distribucion" "$D/iter_$k/validacion.log" | head -1
  fi
done
echo "[$(date +%T)] terminado"
