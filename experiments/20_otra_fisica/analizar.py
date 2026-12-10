"""Experimento 20: el mejor modelo en otra fisica (MuJoCo). Aplica las preguntas P1-P3 del README.

  uv run python experiments/20_otra_fisica/analizar.py [--examen eval_set_v3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun_examen import choques, exito, juntar, leer, pares, pbin  # noqa: E402

RAICES = ("runs/fisica20", "runs/modelo16", "runs/reserva15")
MODELOS = ["clasico", "fpert", "oct_sin", "octava", "hiba"]
CONDS = ["mj0", "mj1", "mj2", "mj1s"]


def frente(a: dict, b: dict) -> str:
    x, y = pares(a, b, "success", solo_posibles=True)
    cx, cy = pares(a, b, "collided")
    return (f"{exito(a) - exito(b):+.1f} puntos, {x} / {y} (p = {pbin(x, y):.2g}); choques {cx} / {cy} "
            f"(p = {pbin(cx, cy):.2g})")


def aporta(a: dict, b: dict) -> bool:
    x, y = pares(a, b, "success", solo_posibles=True)
    cx, cy = pares(a, b, "collided")
    return (exito(a) - exito(b) >= 1.5 and pbin(x, y) < 0.05) or (cx < cy and pbin(cx, cy) < 0.05)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examen", default="dev_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ex = args.examen
    R = {(m, c): leer(m, c, ex, ("runs/fisica20",)) for m in MODELOS for c in CONDS}
    ref = leer("octava", "base", ex, RAICES)
    print(f"`{ex}`. Maniobras posibles completadas y, entre paréntesis, escenarios con choque.\n")
    print("| Modelo | " + " | ".join(f"`{c}`" for c in CONDS) + " |")
    print("|---|" + "---|" * len(CONDS))
    for m in MODELOS:
        print(f"| `{m}` | " + " | ".join("–" if R[m, c] is None else f"{exito(R[m, c]):.1f} % ({choques(R[m, c]):.1f} %)"
                                         for c in CONDS) + " |")
    if ref:
        print(f"\nReferencia en nuestro simulador (`base`): la octava completa el {exito(ref):.1f} % y choca en el "
              f"{choques(ref):.1f} %.")
    o = {c: R["octava", c] for c in CONDS}
    if o["mj1"] is not None:
        print("\n**P2 · ¿Sigue valiendo la pena planificar?** (`mj1`)")
        for m in ("fpert", "clasico"):
            if R[m, "mj1"] is not None:
                x, y = pares(o["mj1"], R[m, "mj1"], "success", solo_posibles=True)
                print(f"- frente a `{m}`: {frente(o['mj1'], R[m, 'mj1'])} → "
                      f"{'sí' if x > y and pbin(x, y) < 0.05 else 'no'}")
    print("\n**P3 · ¿Aporta lo que aprende sin etiquetas?** (`mj1` y `mj2` juntas)")
    for nombre, a, b in (("la corrección lineal (`octava` frente a `oct_sin`)", "octava", "oct_sin"),
                         ("la base aprendida (`hiba` frente a `octava`)", "hiba", "octava")):
        if any(R[m, c] is None for m in (a, b) for c in ("mj1", "mj2")):
            print(f"- {nombre}: faltan resultados")
            continue
        A, B = juntar(R[a, "mj1"], R[a, "mj2"]), juntar(R[b, "mj1"], R[b, "mj2"])
        print(f"- {nombre}: {frente(A, B)} → **{'aporta' if aporta(A, B) else 'no aporta'}**")
        for c in CONDS:
            if R[a, c] is not None and R[b, c] is not None:
                print(f"  - `{c}`: {frente(R[a, c], R[b, c])}")


if __name__ == "__main__":
    main()
