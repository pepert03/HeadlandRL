#!/bin/bash
# ¿Conviene recortar a los rangos de entrenamiento el vehiculo que el filtro pasa a las politicas?
# El oraculo E_pert rinde 3,9 puntos menos con vehiculos fuera de rango si no se le recorta (17 nov), y el mejor
# modelo pasa la estimacion del filtro sin recortar. Solo se nota con vehiculos fuera de rango, que no hay en la
# biblioteca de entrenamiento: se prueba en los 120 escenarios "OOD dinamica" y "OOD ambas" del examen ANTIGUO
# (eval_set_v1), que ya no se usa para cifras finales. Si mejora, se confirma despues en eval_set_v2.
#   bash experiments/11_robustez/recorte_filtro.sh [procesos]
set -u
cd "$(dirname "$0")/../.."
W=${1:-14}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R="todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E"
M="rollout:runs/F_pert/seed_0/student_best.pt:maestros=$R:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro:recup=1:maniobras=atras23"
for V in sin_recorte con_recorte; do
  OUT=runs/robustez/recorte_filtro/$V
  [ -f "$OUT/exam_eval_set_v1_ood_vehiculo/summary.json" ] && continue
  mkdir -p "$OUT"
  S=""; [ "$V" = con_recorte ] && S=":mu_clip=1"
  echo "[$(date +%T)] $V"
  ${UVRUN:-uv run} python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
    --eval-set data/eval/eval_set_v1_ood_vehiculo.json --workers "$W" --calle 3 \
    --model "$M$S" --outdir "$OUT" > "$OUT/examen.log" 2>&1 || echo "  FALLO"
done
echo "[$(date +%T)] terminado"
