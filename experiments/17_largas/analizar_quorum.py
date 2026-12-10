"""Experimento 17, segunda parte: que el planificador con especialistas no intente lo imposible.

  uv run python experiments/17_largas/analizar_quorum.py

Con el conjunto de casos al limite (`dev_borde_v1`, la mitad imposibles): choques en los escenarios imposibles y
maniobras completadas en los posibles, de la octava, de `lar_lote` y de `lar_lote` con cada variante del quorum.
Con el conjunto de desarrollo de siempre (`dev_set_v2`): lo que cuesta cada variante en maniobras. Aplica las
reglas fijadas en el README: si el defecto se reproduce, que variante lo quita sin costar maniobras.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

VARIANTES = ["lar_q4p", "lar_q5p", "lar_q4", "lar_q5"]  # de la menos a la mas restrictiva
NOMBRE = {"lar_q4p": "4 de 5, solo para arrancar", "lar_q5p": "5 de 5, solo para arrancar", "lar_q4": "4 de 5, siempre",
          "lar_q5": "5 de 5, siempre"}
BORDE, DEV = "dev_borde_v1", "dev_set_v2"
P_MAX, PIERDE, EMPATE = 0.05, 1.0, 0.5


def pbin(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def leer(modelo: str, cond: str, examen: str) -> dict | None:
    for raiz in ("runs/reserva17", "runs/reserva15", "runs/modelo16"):
        f = ROOT / raiz / modelo / cond / f"exam_{examen}" / "episodes.csv"
        if f.exists():
            return A.leer(f)
    return None


def imposibles(a: dict, b: dict) -> tuple[int, int, int, int, int]:
    """En los escenarios imposibles: (choques de a, choques de b, solo choca a, solo choca b, n)."""
    ids = [i for i in a if i in b and not int(a[i]["feasible"])]
    ca, cb = sum(int(a[i]["collided"]) for i in ids), sum(int(b[i]["collided"]) for i in ids)
    x = sum(int(a[i]["collided"]) and not int(b[i]["collided"]) for i in ids)
    y = sum(int(b[i]["collided"]) and not int(a[i]["collided"]) for i in ids)
    return ca, cb, x, y, len(ids)


def exito(d: dict) -> float:
    pos = [r for r in d.values() if int(r["feasible"])]
    return 100 * sum(int(r["success"]) for r in pos) / max(len(pos), 1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    modelos = ["octava", "lar_lote"] + VARIANTES
    B = {(m, c): leer(m, c, BORDE) for m in modelos for c in ("base", "ambas")}
    D = {(m, c): leer(m, c, DEV) for m in ["lar_lote"] + VARIANTES for c in ("base", "ambas")}
    print(f"## Casos al límite (`{BORDE}`)\n")
    print("| Modelo | Condición | Imposibles que acaban en choque | Frente a `lar_lote` (solo este / solo `lar_lote`, p) | "
          "Frente a `octava` (solo este / solo `octava`, p) | Posibles completados | Sin tiempo (todos) |")
    print("|---|---|---|---|---|---|---|")
    for m in modelos:
        for c in ("ambas", "base"):
            d = B[m, c]
            if d is None:
                print(f"| {m} | {c} | sin terminar | | | | |")
                continue
            vs = []
            for ref in ("lar_lote", "octava"):
                r = B[ref, c]
                if r is None or ref == m:
                    vs.append("–")
                    continue
                ca, cb, x, y, n = imposibles(d, r)
                vs.append(f"{x} / {y} ({pbin(x, y):.2g})")
            ca, _, _, _, n = imposibles(d, d)
            print(f"| {m} | {c} | {ca} de {n} ({100 * ca / max(n, 1):.1f} %) | {vs[0]} | {vs[1]} | {exito(d):.1f} % | "
                  f"{sum(int(r['timeout']) for r in d.values())} |")
    if B["octava", "ambas"] is None or B["lar_lote", "ambas"] is None:
        print("\nFaltan la octava o `lar_lote`: todavía no se aplica ninguna regla.")
        return
    ca, cb, x, y, n = imposibles(B["lar_lote", "ambas"], B["octava", "ambas"])
    rep = x > y and pbin(x, y) < P_MAX
    print(f"\n## ¿Se reproduce el defecto?\n\nEn los {n} escenarios imposibles con `ambas`, `lar_lote` choca en {ca} y la "
          f"octava en {cb} (solo `lar_lote` {x} / solo la octava {y}, p = {pbin(x, y):.2g}). **{'Sí' if rep else 'No'}**.")
    if not rep:
        print("\nNo se reproduce: no se elige ninguna variante (README).")
    print(f"\n## Lo que cuesta cada variante (`{DEV}`, media de `base` y `ambas`)\n")
    if any(D["lar_lote", c] is None for c in ("base", "ambas")):
        print("Falta `lar_lote`.")
        return
    ref = sum(exito(D["lar_lote", c]) for c in ("base", "ambas")) / 2
    print(f"- lar_lote: {ref:.1f} %")
    cumplen = []
    for k, v in enumerate(VARIANTES):
        if any(D[v, c] is None for c in ("base", "ambas")) or B[v, "ambas"] is None:
            print(f"- {v} ({NOMBRE[v]}): sin terminar.")
            continue
        med = sum(exito(D[v, c]) for c in ("base", "ambas")) / 2
        _, _, x1, y1, _ = imposibles(B[v, "ambas"], B["lar_lote", "ambas"])
        _, _, x2, y2, _ = imposibles(B[v, "ambas"], B["octava", "ambas"])
        quita = x1 < y1 and pbin(x1, y1) < P_MAX and not (x2 > y2 and pbin(x2, y2) < P_MAX)
        barato = med >= ref - PIERDE
        print(f"- {v} ({NOMBRE[v]}): {med:.1f} % ({med - ref:+.1f}). Quita el defecto: **{'sí' if quita else 'no'}**. "
              f"No cuesta maniobras: **{'sí' if barato else 'no'}**.")
        if quita and barato:
            cumplen.append((v, med, k))
    if rep and cumplen:
        mejor = max(c[1] for c in cumplen)
        g = min((c for c in cumplen if mejor - c[1] < EMPATE), key=lambda c: c[2])
        print(f"\nElegida: **{g[0]}** ({NOMBRE[g[0]]}).")
    elif rep:
        print("\nNinguna variante cumple las dos cosas: resultado negativo.")


if __name__ == "__main__":
    main()
