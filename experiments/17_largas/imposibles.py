"""Que pasa en los escenarios imposibles y cuantos tramos usan los aciertos (experimento 17, descriptivo).

  uv run python experiments/17_largas/imposibles.py [--modelos octava lar_lote] [--examenes dev_set_v2 eval_set_v4]

No ejecuta nada. Por modelo y condicion: en los escenarios imposibles, cuantos acaban en choque y con cuantos tramos
recorridos; en los posibles, cuantos aciertos usan mas de 5 tramos (el limite con el que el examen define "posible")
y cuantos choques ocurren despues del quinto tramo. Sirve para decidir como hacer que el planificador no intente lo
que no se puede hacer.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def leer(modelo: str, cond: str, examen: str) -> dict | None:
    for raiz in ("runs/reserva17", "runs/reserva15", "runs/modelo16", "runs/robustez"):
        f = ROOT / raiz / modelo / cond / f"exam_{examen}" / "episodes.csv"
        if f.exists():
            return A.leer(f)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=["octava", "lar_lote"])
    ap.add_argument("--examenes", nargs="+", default=["dev_set_v2", "eval_set_v4"])
    ap.add_argument("--conds", nargs="+", default=["base", "ambas"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")  # noqa: E731
    print("| Conjunto | Condición | Modelo | Imposibles | Chocan | Tramos al chocar | Segundos al chocar (mediana) | "
          "Posibles: aciertos | Con más de 5 tramos | Choques en posibles | De ellos, con más de 5 tramos |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for ex in args.examenes:
        for c in args.conds:
            for m in args.modelos:
                d = leer(m, c, ex)
                if d is None:
                    continue
                imp = [r for r in d.values() if not int(r["feasible"])]
                pos = [r for r in d.values() if int(r["feasible"])]
                ch = [r for r in imp if int(r["collided"])]
                ok = [r for r in pos if int(r["success"])]
                chp = [r for r in pos if int(r["collided"])]
                tr = sorted(collections.Counter(int(f(r, "segments")) for r in ch).items())
                t = f"{np.median([f(r, 'time_s') for r in ch]):.0f}" if ch else "–"
                print(f"| {ex} | {c} | {m} | {len(imp)} | {len(ch)} | {tr} | {t} | {len(ok)} | "
                      f"{sum(f(r, 'segments') > 5 for r in ok)} | {len(chp)} | {sum(f(r, 'segments') > 5 for r in chp)} |")


if __name__ == "__main__":
    main()
