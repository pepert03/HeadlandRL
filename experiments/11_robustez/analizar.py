"""Tabla del examen de robustez (experimento 11).

  uv run python experiments/11_robustez/analizar.py [--raiz runs/robustez] [--examen eval_set_v2]

Por modelo y condicion: maniobras posibles completadas (como siempre, con 5 tramos o menos y siguiendo por la
calle), choques y tiempo agotado sobre todos los escenarios, y la comparacion escenario a escenario con la
condicion `base` del mismo modelo (McNemar exacto). Con dinamica reservada, giros a izquierdas frente a derechas.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

CONDS = ["base", "sensores", "reservada", "ambas", "nivel0", "nivel1", "sensores2", "reservada05"]  # las 4 ultimas, secundarias
NOMBRES = {"mejor": "Mejor modelo (exp. 10)", "destilado": "Red destilada (exp. 12)", "fpert": "F_pert",
           "clasico": "Clásica (vehículo medio)"}


def leer(path: Path) -> dict[int, dict]:
    with open(path, newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def mcnemar(a: dict, b: dict, col: str = "success") -> tuple[int, int, float]:
    """(solo acierta a, solo acierta b, p exacta de dos colas) en los escenarios posibles comunes."""
    ids = [i for i in a if i in b and int(a[i]["feasible"])]
    n01 = sum(int(a[i][col]) and not int(b[i][col]) for i in ids)
    n10 = sum(int(b[i][col]) and not int(a[i][col]) for i in ids)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)
    return n01, n10, p


def tasa(rows, col, cond=lambda r: True) -> tuple[float, int]:
    sub = [r for r in rows if cond(r)]
    return (sum(int(float(r[col])) for r in sub) / len(sub) if sub else float("nan")), len(sub)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/robustez")
    ap.add_argument("--examen", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = Path(args.raiz)
    for m in [d.name for d in sorted(raiz.iterdir()) if d.is_dir()]:
        datos = {c: leer(raiz / m / c / f"exam_{args.examen}" / "episodes.csv") for c in CONDS
                 if (raiz / m / c / f"exam_{args.examen}" / "episodes.csv").exists()}
        if not datos:
            continue
        print(f"\n## {NOMBRES.get(m, m)}\n")
        print("| Condición | Completadas | …con ≤ 5 tramos | …y sigue por la calle | Choques | Sin tiempo | "
              "Frente a base: pierde / gana (p) |")
        print("|---|---|---|---|---|---|---|")
        for c, d in datos.items():
            rows = list(d.values())
            pos = lambda r: int(r["feasible"]) == 1  # noqa: E731
            ok, n = tasa(rows, "success", pos)
            ok5 = sum(int(r["success"]) and int(r["segments"]) <= 5 for r in rows if pos(r)) / n
            calle = tasa(rows, "success_calle", pos)[0] if "success_calle" in rows[0] else float("nan")
            cho, tmo = tasa(rows, "collided")[0], tasa(rows, "timeout")[0]
            comp = "–"
            if c != "base" and "base" in datos:
                n01, n10, p = mcnemar(datos["base"], d)
                comp = f"{n01} / {n10} (p = {p:.3g})"
            print(f"| {c} | {ok:.1%} (n = {n}) | {ok5:.1%} | {calle:.1%} | {cho:.1%} | {tmo:.1%} | {comp} |")
        for c in ("reservada", "ambas"):
            if c in datos and "mirror" in next(iter(datos[c].values())):
                rows = [r for r in datos[c].values() if int(r["feasible"])]
                iz, ni = tasa(rows, "success", lambda r: int(r["mirror"]) == 1)
                de, nd = tasa(rows, "success", lambda r: int(r["mirror"]) == 0)
                print(f"\n{c}: giros a izquierdas {iz:.1%} (n = {ni}), a derechas {de:.1%} (n = {nd}).")
                if "base" in datos:
                    b = [r for r in datos["base"].values() if int(r["feasible"])]
                    iz0 = tasa(b, "success", lambda r: int(r["mirror"]) == 1)[0]
                    de0 = tasa(b, "success", lambda r: int(r["mirror"]) == 0)[0]
                    print(f"  (en base, esos mismos escenarios: {iz0:.1%} y {de0:.1%})")
        if "ms_plan" in next(iter(next(iter(datos.values())).values())):
            for c, d in datos.items():
                ms = [float(r["ms_plan"]) for r in d.values()]
                print(f"  {c}: {sum(ms) / len(ms):.0f} ms por decisión")


if __name__ == "__main__":
    main()
