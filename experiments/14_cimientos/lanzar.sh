#!/bin/bash
# Lanza en el CESGA el experimento 14 (cimientos). Ejecutar en el cluster, tras sincronizar el codigo:
#   ssh ft3 'cd $STORE/HeadlandRL && bash experiments/14_cimientos/lanzar.sh'
#   ... lanzar.sh A        solo la parte A original (4 variantes: entrenar y examinar)
#   ... lanzar.sh E        solo la enmienda de la parte A (3 variantes con kl_adaptativo)
#   ... lanzar.sh G        solo la confirmacion de la ganadora de la busqueda de ajustes (2 variantes)
#   ... lanzar.sh B        solo la parte B (planificador sin politicas aprendidas)
#   ... lanzar.sh C        solo la parte C1 (errores de localizacion que duran)
# Sin argumento, todo. Cada variante son 10 entrenamientos (9 nucleos, o 33 las de 32 simuladores) y un examen
# que espera solo a SUS entrenamientos (afterany: tambien si alguno falla). Los de 33 nucleos entran sobre todo
# de noche (cuota del grupo). Limite del cluster: 100 trabajos enviados.
set -euo pipefail
cd "$STORE/HeadlandRL"
mkdir -p runs/slurm
QUE=${1:-AEBC}

variante() {  # variante <condicion> <linea de cluster/tareas/cimientos_examen.txt> [grande]
  local C=$1 K=$2 EXTRA=() ENVS=8 J
  if [[ ${3:-} == grande ]]; then EXTRA=(--cpus-per-task=33 --mem=24G); ENVS=32; fi
  J=$(sbatch --parsable --job-name="$C" --array=0-9 "${EXTRA[@]}"         --export=ALL,COND=$C,NO_EXAM=1,N_ENVS=$ENVS cluster/train.sbatch)
  sbatch --job-name=cim_examen --dependency="afterany:$J" --array="$K-$K"          --export=ALL,TAREAS=cluster/tareas/cimientos_examen.txt cluster/lote.sbatch > /dev/null
  echo "$C: entrenamientos $J y su examen (linea $K)"
}

if [[ $QUE == *A* ]]; then
  variante E_pert_norm 0
  variante E_pert_norm_ln 1
  variante E_pert_lote 2 grande
  variante E_pert_lote_ancha 3 grande
fi
if [[ $QUE == *E* ]]; then
  variante E_pert_norm_kl 4
  variante E_pert_norm_ln_kl 5
  variante E_pert_lote_ancha_kl 6 grande
fi
if [[ $QUE == *G* ]]; then  # confirmacion de la ganadora de la busqueda (no entra en el "todo" por defecto)
  variante E_pert_gan 7
  variante E_pert_gan_lote 8 grande
fi
if [[ $QUE == *B* ]]; then
  sbatch --job-name=cim_sinpol --array=0-5 --export=ALL,TAREAS=cluster/tareas/cimientos_sinpol.txt cluster/lote.sbatch
fi
if [[ $QUE == *C* ]]; then
  sbatch --job-name=cim_gps --array=0-2 --export=ALL,TAREAS=cluster/tareas/cimientos_gps.txt cluster/lote.sbatch
fi
echo "trabajos en cola: $(squeue -u "$USER" -h -r | wc -l)"
