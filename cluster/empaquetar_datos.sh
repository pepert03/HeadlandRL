#!/bin/bash
# Junta en un solo fichero (datos.tar) los episodios de entrenamientos TERMINADOS, para no agotar la cuota de
# NUMERO de ficheros de $STORE (300 000 en toda la cuenta; cada entrenamiento deja unos 3 000 en datos/).
# No se pierde nada: se comprueba el tar contra la carpeta antes de borrarla. Para recuperarla:
#   tar -xf runs/<...>/seed_N/datos.tar -C runs/<...>/seed_N
# Uso: sbatch cluster/empaquetar_datos.sh runs/latente23/seed_0 runs/latente23/seed_1 ...
#SBATCH --job-name=empaq
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --output=runs/slurm/%x_%j.out
set -uo pipefail
cd "$STORE/HeadlandRL"

uno() {
  p="$1"
  if ! { [ -f "$p/FIN" ] && [ -f "$p/modelo.pt" ] && [ -d "$p/datos" ] && [ ! -e "$p/datos.tar" ]; }; then
    echo "SALTA $p (no esta terminado, no tiene datos/ o ya tiene datos.tar)"
    return 0
  fi
  n=$(find "$p/datos" -type f | wc -l)
  if ! tar -cf "$p/datos.tar.parcial" -C "$p" datos; then
    echo "MAL al empaquetar $p"
    rm -f "$p/datos.tar.parcial"
    return 1
  fi
  m=$(tar -tf "$p/datos.tar.parcial" | grep -vc '/$')
  if [ "$n" != "$m" ] || ! tar -df "$p/datos.tar.parcial" -C "$p" > /dev/null 2>&1; then
    echo "MAL al comprobar $p ($n ficheros en la carpeta, $m en el tar): no se borra nada"
    rm -f "$p/datos.tar.parcial"
    return 1
  fi
  mv "$p/datos.tar.parcial" "$p/datos.tar" && rm -rf "$p/datos" && echo "OK $p: $n ficheros en 1"
}
export -f uno
printf '%s\n' "$@" | xargs -P 6 -I{} bash -c 'uno {}'
est=$?
echo "[$(date +%T)] terminado (estado $est)"
exit $est
