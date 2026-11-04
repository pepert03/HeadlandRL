"""Referencia de backplay del caso A con Hybrid A* (huella completa).

Sustituye a `search_reference.py`: con la huella real del Twizy la busqueda
aleatoria open-loop ya no encuentra la maniobra. El planificador esta en
`headland_rl.classical.hybrid_astar`.

Uso:
  uv run python scripts/plan_reference.py            # -> data/references/reference_A.npy
  uv run python scripts/plan_reference.py --H 4.5 --out /tmp/ref.npy
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from headland_rl.classical.hybrid_astar import SUB, count_segments, plan
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=float, default=None, help="anchura de cabecera (defecto: nominal)")
    ap.add_argument("--out", default="data/references/reference_A.npy")
    args = ap.parse_args()

    crop = CropParams() if args.H is None else CropParams(headland_width=args.H)
    p = EpisodeParams(vehicle=VehicleParams(), crop=crop)
    t0 = time.time()
    poses, n = plan(p)
    print(f"H={crop.headland_width} Rmin={p.vehicle.r_min:.2f} expansiones={n} "
          f"t={time.time() - t0:.0f}s")
    if poses is None:
        print("SIN SOLUCION")
        sys.exit(1)
    n_seg = count_segments(poses)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, poses)
    print(f"{len(poses)} poses, {n_seg} segmentos, longitud {len(poses) * SUB:.1f} m -> {args.out}")


if __name__ == "__main__":
    main()
