"""Experimento 19, parte A: el techo de la prudencia selectiva, sin ejecutar nada.

  uv run python experiments/19_posible/techo.py [--modelo runs/posible19/posible.npz]

Con los resultados que ya existen del experimento 17 (`lar_lote` y `lar_lote` con quorum de 4 siempre, `lar_q4`),
compone escenario a escenario lo que haria un planificador que solo es prudente donde la maniobra parece imposible:
  - quorum: `lar_q4` en los escenarios marcados y `lar_lote` en el resto;
  - veto: no moverse en los marcados (ni completa ni choca) y `lar_lote` en el resto.
"Marcado" es: imposible de verdad (el oraculo) o probabilidad del modelo por debajo de un umbral, calculada con el
vehiculo REAL. Es un techo: al conducir el vehiculo no se conoce y el filtro tarda unos segundos en estimarlo.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from posible import Posible  # noqa: E402


def pbin(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def leer(modelo: str, cond: str, examen: str) -> dict:
    f = ROOT / "runs/reserva17" / modelo / cond / f"exam_{examen}" / "episodes.csv"
    return {int(r["id"]): r for r in csv.DictReader(open(f, encoding="utf-8"))}


def probabilidades(m: Posible, examen: str) -> dict:
    out = {}
    for s in json.load(open(ROOT / f"data/eval/{examen}.json", encoding="utf-8"))["scenarios"]:
        v, c = s["params"]["vehicle"], s["params"]["crop"]
        out[int(s["id"])] = float(m.prob(c["headland_width"], c["row_spacing"], c["n_lanes"], v["L"],
                                         math.radians(v["delta_max_deg"]), c.get("end_angle_deg", 0.0)))
    return out


PARADO = {"success": 0, "collided": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="runs/posible19/posible.npz")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = Posible.cargar(ROOT / args.modelo)
    marcas = [("oráculo", None)] + [(f"modelo, umbral {u}", u) for u in (0.2, 0.3, 0.5, 0.7)]
    for examen in ("dev_borde_v1", "dev_set_v2"):
        p = probabilidades(m, examen)
        for cond in ("ambas", "base"):
            a, q = leer("lar_lote", cond, examen), leer("lar_q4", cond, examen)
            try:
                o = leer("octava", cond, examen)
            except FileNotFoundError:
                o = None
            ids = sorted(a)
            pos = [i for i in ids if int(a[i]["feasible"])]
            imp = [i for i in ids if not int(a[i]["feasible"])]
            ex = lambda d: 100 * sum(int(d[i]["success"]) for i in pos) / len(pos)  # noqa: E731
            ch = lambda d, s: sum(int(d[i]["collided"]) for i in s)  # noqa: E731
            print(f"\n**`{examen}`, `{cond}`** ({len(pos)} posibles y {len(imp)} imposibles). `lar_lote`: {ex(a):.1f} % "
                  f"de las posibles, {ch(a, imp)} choques en imposibles y {ch(a, ids)} en total"
                  + (f"; octava: {ex(o):.1f} %, {ch(o, imp)} y {ch(o, ids)}" if o else "") + ".\n")
            print("| Dónde es prudente | Modo | Posibles completadas | Choques en imposibles | Choques en total |"
                  + (" Imposibles: solo choca esta / solo la octava (p) |" if o else ""))
            print("|---|---|---|---|---|" + ("---|" if o else ""))
            for nombre, u in marcas:
                marcado = {i: (not int(a[i]["feasible"])) if u is None else p[i] < u for i in ids}
                for modo, otro in (("quórum", q), ("veto", None)):
                    mix = {i: ((otro[i] if otro else PARADO) if marcado[i] else a[i]) for i in ids}
                    fila = f"| {nombre} | {modo} | {ex(mix):.1f} % | {ch(mix, imp)} | {ch(mix, ids)} |"
                    if o:
                        x = sum(int(mix[i]["collided"]) and not int(o[i]["collided"]) for i in imp)
                        y = sum(int(o[i]["collided"]) and not int(mix[i]["collided"]) for i in imp)
                        fila += f" {x} / {y} ({pbin(x, y):.2g}) |"
                    print(fila)


if __name__ == "__main__":
    main()
