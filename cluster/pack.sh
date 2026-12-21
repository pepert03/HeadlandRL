#!/bin/bash
# Packs data/ of closed experiments into data.tar (one per model) to reduce the number of files.
cd $STORE/HeadlandRL/runs || exit 1
[ $# -gt 0 ] || set -- latent37/seed_* latent37c/seed_* latent39/seed_* latent39t20i/seed_* latent39t50/seed_*
for d in "$@"; do
  [ -d "$d/data" ] || continue
  n=$(find "$d/data" -type f | wc -l)
  nice tar cf "$d/data.tar" -C "$d" data || { echo "tar FAILED $d"; continue; }
  m=$(tar tf "$d/data.tar" | grep -v '/$' | wc -l)
  if [ "$n" = "$m" ]; then rm -rf "$d/data"; echo "ok $d $n"; else echo "MISMATCH $d $n $m"; fi
done
echo DONE
