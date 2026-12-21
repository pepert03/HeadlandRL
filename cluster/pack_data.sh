#!/bin/bash
# Packs the episodes of FINISHED training runs into a single file (data.tar), so as not to exhaust the
# file-COUNT quota of $STORE (300,000 for the whole account; each training run leaves about 3,000 in data/).
# Nothing is lost: the tar is checked against the folder before deleting it. To restore it:
#   tar -xf runs/<...>/seed_N/data.tar -C runs/<...>/seed_N
# Usage: sbatch cluster/pack_data.sh runs/latent23/seed_0 runs/latent23/seed_1 ...
#SBATCH --job-name=empaq
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --output=runs/slurm/%x_%j.out
set -uo pipefail
cd "$STORE/HeadlandRL"

pack_one() {
  p="$1"
  if ! { [ -f "$p/DONE" ] && [ -f "$p/model.pt" ] && [ -d "$p/data" ] && [ ! -e "$p/data.tar" ]; }; then
    echo "SKIP $p (not finished, no data/ or already has data.tar)"
    return 0
  fi
  n=$(find "$p/data" -type f | wc -l)
  if ! tar -cf "$p/data.tar.partial" -C "$p" data; then
    echo "FAILED to pack $p"
    rm -f "$p/data.tar.partial"
    return 1
  fi
  m=$(tar -tf "$p/data.tar.partial" | grep -vc '/$')
  if [ "$n" != "$m" ] || ! tar -df "$p/data.tar.partial" -C "$p" > /dev/null 2>&1; then
    echo "FAILED to verify $p ($n files in the folder, $m in the tar): nothing deleted"
    rm -f "$p/data.tar.partial"
    return 1
  fi
  mv "$p/data.tar.partial" "$p/data.tar" && rm -rf "$p/data" && echo "OK $p: $n files into 1"
}
export -f pack_one
printf '%s\n' "$@" | xargs -P 6 -I{} bash -c 'pack_one {}'
est=$?
echo "[$(date +%T)] done (status $est)"
exit $est
