#!/bin/bash
# Examen de robustez (experimento 11) sobre eval_set_v2 (o el examen que diga EVAL).
#   bash experiments/11_robustez/examen.sh [procesos] [condiciones] [modelos]
#   -> $RAIZ/<modelo>/<condicion>/exam_<examen>/      (RAIZ = runs/robustez por defecto)
# Salta lo que ya esta hecho, asi que se puede relanzar si se corta. Cada examen se reintenta hasta 3 veces (el
# almacenamiento del cluster falla a veces con "uv: Permission denied").
#
# Condiciones del protocolo (dinamica no modelada de nivel 0,5): base, sensores, reservada, ambas.
# Experimento 20: mj0, mj1, mj2 y mj1s (otra fisica, MuJoCo, con terreno cada vez mas dificil).
# Experimento 31: mj1s2 (como mj1s con el doble de ruido de sensores, diciendoselo al filtro).
# Experimento 34: fisica que ningun modelo ha visto, en MuJoCo: mjr (campo con la dinamica reservada de los
# actuadores), mjb (barro) y mjl (ladera); con una s al final (mjrs, mjbs, mjls), ademas con ruido de sensores.
# Experimento 35: mjlr y mjlrs (ladera y ademas la dinamica reservada de los actuadores; la fisica apartada).
# Experimento 14 (C1): gps, gps_ambas y gps2 (errores de localizacion que duran, x1 y x2; con ruido de sensores).
# Secundarias: nivel0 y nivel1 (sin nada mas, con dinamica no modelada de nivel 0 y 1), sensores2 (el doble de
# ruido del que se le dice al filtro), reservada05, y la curva de rotura: reservada15, reservada2 (dinamica
# reservada x1,5 y x2) y sensores2b, sensores3, sensores4 (ruido x2, x3 y x4, diciendoselo al filtro).
#
# Modelos:
#   fpert, clasico, mejor (quinta ronda del experimento 10), mejor_clip
#   sinpol              el planificador sin politicas aprendidas (experimento 14, parte B)
#   septima             la septima ronda (mejor modelo del 17 nov 2026 hasta el experimento 13)
#   octava              la septima con las 10 politicas de E_pert_obl en la reserva: el mejor modelo desde el
#                       experimento 13 (fin de calle oblicuo, 17 nov 2026)
#   ronda1..ronda4      las rondas anteriores del experimento 10 (10 politicas, 70, + vehiculos, + filtro)
#   sub=K               el mejor modelo con un subconjunto al azar (semilla K) de 35 de las 70 politicas
#   mejor71             el mejor modelo con la red DESTILADO anadida a la reserva
#   plan=NOMBRE@SPEC    el mejor modelo con opciones extra del planificador (SPEC, formato del experimento 10)
#   destilado           la red DESTILADO sola (NOMBRE_DESTILADO da nombre a la carpeta)
#   alumno=COND         el alumno runs/COND/seed_$SEMILLA/student_best.pt con su configuracion
#   oraculo=COND        el oraculo runs/COND/seed_$SEMILLA/best_model.zip con su configuracion
#   obl=NOMBRE@C1+C2    la septima ronda con las politicas de las condiciones C1, C2... anadidas a la reserva
#                       (las semillas que existan); experimento 13, fin de calle oblicuo
#   solo=NOMBRE@C1+C2   reserva pequena: la politica propia y las de las condiciones C1, C2... (experimento 15)
#   oct=NOMBRE@SPEC     la octava ronda con opciones extra del planificador (experimento 16, p. ej. techo=1)
#   lat=NOMBRE@FICHERO  el modelo del mundo latente del experimento 21 (FICHERO.pt[:plan=0] = su politica sola)
#   oct0=NOMBRE@SPEC    la octava ronda SIN la correccion aprendida mientras conduce (residuo=0) y con opciones extra
# Otras variables: EVAL (examen), MAXSTEPS (pasos maximos por episodio), SENS, SEMILLA y ALUMNO (alumno que hace
# de politica propia del planificador; por defecto runs/F_pert/seed_0/student_best.pt).
set -u
cd "$(dirname "$0")/../.."
W=${1:-12}
CONDS=${2:-"base sensores reservada ambas"}
MODELOS=${3:-"fpert clasico mejor"}
EVAL=${EVAL:-data/eval/eval_set_v2.json}
RAIZ=${RAIZ:-runs/robustez}
SENS=${SENS:-1}  # ruido que el filtro da por sabido cuando hay ruido de sensores (elegido en la biblioteca)
SEMILLA=${SEMILLA:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R="todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E"
RO="rollout:${ALUMNO:-runs/F_pert/seed_0/student_best.pt}"
# con otro alumno como politica propia, 'todos' son los oraculos de ese alumno: se anaden los de E_pert
[ -n "${ALUMNO:-}" ] && R="$R+E_pert"
OPC="modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro:recup=1:maniobras=atras23"
MEJOR="$RO:maestros=$R:$OPC"
SEPTIMA="perezoso=0.05:tramos=5:w_cambio=0.03:inicio=1:residuo=1"

for C in $CONDS; do
  U=0.5; SF=$SENS; G=0; FIS=""
  case $C in
    base) S=0; D=0 ;;
    sensores) S=1; D=0 ;;
    reservada) S=0; D=1 ;;
    ambas) S=1; D=1 ;;
    nivel0) S=0; D=0; U=0 ;;
    nivel1) S=0; D=0; U=1 ;;
    sensores2) S=2; D=0 ;;
    reservada05) S=0; D=0.5 ;;
    reservada15) S=0; D=1.5 ;;
    reservada2) S=0; D=2 ;;
    sensores2b) S=2; D=0; SF=2 ;;
    sensores3) S=3; D=0; SF=3 ;;
    sensores4) S=4; D=0; SF=4 ;;
    # experimento 14, parte C1: errores de localizacion que duran (sesgo, saltos y retardo), ademas del ruido
    gps) S=1; D=0; G=1 ;;
    gps_ambas) S=1; D=1; G=1 ;;
    gps2) S=1; D=0; G=2 ;;
    # experimento 20: otra fisica (MuJoCo) con terreno firme (mj0), de campo (mj1) o dificil (mj2); mj1s, ademas,
    # con ruido de sensores. La dinamica reservada no se aplica: lo no previsto lo pone la fisica
    mj0) S=0; D=0; FIS="--fisica mujoco --terreno-level 0" ;;
    mj1) S=0; D=0; FIS="--fisica mujoco --terreno-level 1" ;;
    mj2) S=0; D=0; FIS="--fisica mujoco --terreno-level 2" ;;
    mj1s) S=1; D=0; FIS="--fisica mujoco --terreno-level 1" ;;
    mj1s2) S=2; D=0; SF=2; FIS="--fisica mujoco --terreno-level 1" ;;
    # experimento 34: fisica no vista. mjr = terreno de campo con la dinamica reservada de los actuadores (ruedas
    # descentradas, direccion lenta, tope de giro recortado, avance distinto del que marcan las ruedas); mjb =
    # barro (agarre 0,18-0,28); mjl = ladera (11-15 grados). Con s, ademas con ruido de sensores
    mjr) S=0; D=1; FIS="--fisica mujoco --terreno-level 1" ;;
    mjrs) S=1; D=1; FIS="--fisica mujoco --terreno-level 1" ;;
    mjb) S=0; D=0; FIS="--fisica mujoco --terreno-level 1 --terreno-familia barro" ;;
    mjbs) S=1; D=0; FIS="--fisica mujoco --terreno-level 1 --terreno-familia barro" ;;
    mjl) S=0; D=0; FIS="--fisica mujoco --terreno-level 1 --terreno-familia ladera" ;;
    mjls) S=1; D=0; FIS="--fisica mujoco --terreno-level 1 --terreno-familia ladera" ;;
    # experimento 35: fisica apartada, ladera y ademas la dinamica reservada de los actuadores
    mjlr) S=0; D=1; FIS="--fisica mujoco --terreno-level 1 --terreno-familia ladera" ;;
    mjlrs) S=1; D=1; FIS="--fisica mujoco --terreno-level 1 --terreno-familia ladera" ;;
    *) echo "condicion desconocida: $C"; exit 1 ;;
  esac
  for M in $MODELOS; do
    CFG=configs/train_F_pert.yaml
    NOMBRE=$M; EXTRA=""; FILTRO=0
    case $M in
      fpert) MODEL="runs/F_pert/seed_0/student_best.pt"; EXTRA="--geometry map" ;;
      alumno=*) COND=${M#alumno=}; MODEL="runs/$COND/seed_$SEMILLA/student_best.pt"; EXTRA="--geometry map"
                CFG=configs/train_$COND.yaml; NOMBRE=alumnos/$COND/seed_$SEMILLA
                [ -f "$MODEL" ] || { echo "[$(date +%T)] no existe $MODEL"; continue; } ;;
      oraculo=*) COND=${M#oraculo=}; MODEL="runs/$COND/seed_$SEMILLA/best_model.zip"
                 CFG=configs/train_$COND.yaml; NOMBRE=oraculos/$COND/seed_$SEMILLA
                 [ -f "$MODEL" ] || { echo "[$(date +%T)] no existe $MODEL"; continue; } ;;
      obl=*) P=${M#obl=}; NOMBRE=${P%%@*}; X=""
             for COND in $(echo "${P#*@}" | tr '+' ' '); do
               for F in runs/$COND/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
             done
             [ -n "$X" ] || { echo "[$(date +%T)] $NOMBRE: no hay politicas de ${P#*@}"; continue; }
             MODEL="$MEJOR:$SEPTIMA:extra=${X#+}"; FILTRO=1 ;;
      # experimento 15: reserva pequena, solo la politica propia y las de las condiciones C1, C2... (sin las 70
      # de siempre), con el planificador de la septima ronda
      solo=*) P=${M#solo=}; NOMBRE=${P%%@*}; X=""
              for COND in $(echo "${P#*@}" | tr '+' ' '); do
                for F in runs/$COND/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
              done
              [ -n "$X" ] || { echo "[$(date +%T)] $NOMBRE: no hay politicas de ${P#*@}"; continue; }
              MODEL="$RO:maestros=propio:$OPC:$SEPTIMA:extra=${X#+}"; FILTRO=1 ;;
      # experimento 21: modelo del mundo latente entrenado en MuJoCo (lat=NOMBRE@fichero.pt[:opciones])
      lat=*) P=${M#lat=}; NOMBRE=${P%%@*}; MODEL="latente:${P#*@}"; CFG=configs/train_lat_mj.yaml
             case "$P" in *mu=filtro*) FILTRO=1 ;; esac  # experimento 24: el filtro recibe `sens` si hay ruido
             F=${P#*@}; F=${F%%:*}; F=${F%%+*}  # varios modelos separados por + (experimento 27): se mira el primero
             [ -f "$F" ] || { echo "[$(date +%T)] no existe $F"; continue; } ;;
      clasico) MODEL="clasico:nominal" ;;
      # experimento 14, parte B: el planificador con candidatas clasicas (Hybrid A* + seguidor) en lugar de
      # politicas aprendidas; el filtro, las muestras y la correccion aprendida, como la septima ronda
      sinpol) MODEL="sinpol:hipotesis=4:residuo=1"; FILTRO=1 ;;
      mejor) MODEL="$MEJOR"; FILTRO=1 ;;
      # septima ronda, el mejor modelo desde el 17 nov 2026: la quinta con el planificador perezoso, preferencia
      # por maniobras cortas con apertura y la correccion aprendida mientras conduce
      septima) MODEL="$MEJOR:$SEPTIMA"; FILTRO=1 ;;
      # octava ronda: la septima con las 10 politicas entrenadas con el fin de calle oblicuo (experimento 13)
      octava) X=""; for F in runs/E_pert_obl/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
              MODEL="$MEJOR:$SEPTIMA:extra=${X#+}"; FILTRO=1 ;;
      # experimento 17: la septima ronda con las politicas de las condiciones C1, C2... y opciones extra del
      # planificador (res=NOMBRE@C1+C2@SPEC)
      res=*) P=${M#res=}; NOMBRE=${P%%@*}; Q=${P#*@}; X=""
             for COND in $(echo "${Q%%@*}" | tr '+' ' '); do
               for F in runs/$COND/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
             done
             [ -n "$X" ] || { echo "[$(date +%T)] $NOMBRE: no hay politicas de ${Q%%@*}"; continue; }
             MODEL="$MEJOR:$SEPTIMA:extra=${X#+}:${Q#*@}"; FILTRO=1 ;;
      # la octava ronda con opciones extra del planificador (experimento 16: techo=1, modelo interno exacto)
      oct=*) P=${M#oct=}; NOMBRE=${P%%@*}
             X=""; for F in runs/E_pert_obl/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
             MODEL="$MEJOR:$SEPTIMA:extra=${X#+}:${P#*@}"; FILTRO=1 ;;
      # la octava sin la correccion aprendida (experimento 20: cuanto aporta cada pieza aprendida en otra fisica)
      oct0=*) P=${M#oct0=}; NOMBRE=${P%%@*}
              X=""; for F in runs/E_pert_obl/seed_*/best_model.zip; do [ -f "$F" ] && X="$X+$F"; done
              MODEL="$MEJOR:${SEPTIMA%:residuo=1}:residuo=0:extra=${X#+}:${P#*@}"; FILTRO=1 ;;
      # el mejor modelo recortando a los rangos de entrenamiento el vehiculo que el filtro pasa a las politicas
      mejor_clip) MODEL="$MEJOR:mu_clip=1"; FILTRO=1 ;;
      ronda1) MODEL="$RO:maestros=todos" ;;
      ronda2) MODEL="$RO:maestros=$R" ;;
      ronda3) MODEL="$RO:maestros=$R:hipotesis=4:filtro=8" ;;
      ronda4) MODEL="$RO:maestros=$R:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro"; FILTRO=1 ;;
      sub=*) K=${M#sub=}; MODEL="$MEJOR:sub=s${K}n35"; NOMBRE=reserva35/s$K; FILTRO=1 ;;
      mejor71) MODEL="$MEJOR:extra=${DESTILADO:?falta DESTILADO=<red .zip>}"; FILTRO=1 ;;
      plan=*) P=${M#plan=}; NOMBRE=${P%%@*}; MODEL="$MEJOR:${P#*@}"; FILTRO=1 ;;
      destilado) MODEL="destilado:${DESTILADO:?falta DESTILADO=<red .zip>}"; FILTRO=1
                 NOMBRE=${NOMBRE_DESTILADO:-destilado} ;;
      *) echo "modelo desconocido: $M"; exit 1 ;;
    esac
    [ "$FILTRO" = 1 ] && [ "$S" != "0" ] && MODEL="$MODEL:sens=$SF"
    [ -n "${MAXSTEPS:-}" ] && EXTRA="$EXTRA --max-steps $MAXSTEPS"
    OUT=$RAIZ/$NOMBRE/$C
    HECHO="$OUT/exam_$(basename "$EVAL" .json)/summary.json"
    if [ -f "$HECHO" ]; then echo "[$(date +%T)] $NOMBRE/$C ya hecho"; continue; fi
    mkdir -p "$OUT"
    echo "[$(date +%T)] $NOMBRE / $C"
    for INTENTO in 1 2 3; do
      # shellcheck disable=SC2086
      ${UVRUN:-uv run} python scripts/evaluate_regimes.py --config "$CFG" --unmodeled-level $U \
        --eval-set "$EVAL" --workers "$W" --sensor-level $S --reservada-level $D --gps-level $G --calle 3 $FIS $EXTRA \
        --model "$MODEL" --outdir "$OUT" > "$OUT/examen.log" 2>&1 && break
      echo "  intento $INTENTO fallido: $(tail -1 "$OUT/examen.log" | cut -c1-150)"
      sleep 20
    done
    [ -f "$HECHO" ] || echo "  FALLO: ver $OUT/examen.log"
  done
done
echo "[$(date +%T)] terminado"
