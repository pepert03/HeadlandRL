"""Elige el umbral de riesgo del escudo con la biblioteca de ENTRENAMIENTO (nunca con el examen).

Lee runs/mundo/calibracion/riesgo_<x>/seed_<s>/exam_selector_lib_v1/episodes.csv (F_pert + escudo, nivel
0,5) y escribe en runs/mundo/umbral.txt el umbral y el horizonte ("riesgo h") con mas exito medio.
riesgo=1 es F_pert sin escudo.

  uv run python experiments/04_modelo_mundo_latente/elegir_umbral.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/mundo/calibracion"


def main() -> None:
    res = {}
    for d in sorted(BASE.glob("riesgo_*")):
        rates, cols, inter = [], [], []
        for f in sorted(d.glob("seed_*/exam_selector_lib_v1/episodes.csv")):
            with open(f, newline="") as fh:
                rows = [r for r in csv.DictReader(fh) if r["feasible"] == "1"]
            rates.append(np.mean([int(r["success"]) for r in rows]))
            cols.append(np.mean([int(r["collided"]) for r in rows]))
            inter.append(np.mean([int(r.get("trigger") or 0) for r in rows]))
        if rates:
            parts = d.name.split("_")  # riesgo_<x> (horizonte 10) o riesgo_<x>_h<n>
            x = (float(parts[1]), int(parts[2][1:]) if len(parts) > 2 else 10)
            res[x] = (float(np.mean(rates)), float(np.mean(cols)), float(np.mean(inter)), len(rates))
    for (x, h), (s, c, i, n) in sorted(res.items()):
        print(f"riesgo {x:<6g} h {h:2d}: exito {s:.2%}, choques {c:.1%}, "
              f"pasos intervenidos por episodio {i:.1f} (n={n})")
    best = max(res, key=lambda x: res[x][0])
    (ROOT / "runs/mundo/umbral.txt").write_text(f"{best[0]} {best[1]}\n")
    print(f"-> elegido: riesgo {best[0]}, horizonte {best[1]}")


if __name__ == "__main__":
    main()
