"""Parte C1 del experimento 14: errores de localizacion que duran (sesgo, saltos y retardo).

  uv run python experiments/14_cimientos/analizar_gps.py [--raiz runs/robustez] [--examen eval_set_v2]

Compara, escenario a escenario (McNemar exacto), cada condicion con GPS con su referencia sin el: `gps` y `gps2`
frente a `sensores` (mismo ruido de sensores), y `gps_ambas` frente a `ambas` (ademas, dinamica desconocida).
Criterio (README, fijado antes de examinar), para el mejor modelo (`octava`): el resultado se sostiene si pierde
menos de 5 puntos en `gps` y en `gps_ambas` y choca en menos del 2 % de los escenarios.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_robustez"))

from analizar import leer, mcnemar, tasa  # noqa: E402

PARES = [("gps", "sensores"), ("gps2", "sensores"), ("gps_ambas", "ambas")]
MODELOS = {"octava": "Mejor modelo (octava ronda)", "fpert": "F_pert (una política)", "clasico": "Clásica (vehículo medio)",
           "sinpol": "Planificador sin políticas"}
MAX_PIERDE, MAX_CHOQUES = 5.0, 2.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/robustez")
    ap.add_argument("--examen", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = ROOT / args.raiz
    veredicto = {}
    for m, nombre in MODELOS.items():
        datos = {}
        for c in {x for par in PARES for x in par}:
            f = raiz / m / c / f"exam_{args.examen}" / "episodes.csv"
            if f.exists():
                datos[c] = leer(f)
        if not any(g in datos for g, _ in PARES):
            continue
        print(f"\n## {nombre}\n")
        print("| Condición | Completadas | Choques | Referencia | Completadas (ref.) | Choques (ref.) | Diferencia | "
              "Pierde / gana (p) |")
        print("|---|---|---|---|---|---|---|---|")
        for g, r in PARES:
            if g not in datos or r not in datos:
                continue
            a, b = datos[r], datos[g]
            pos = lambda x: int(x["feasible"]) == 1  # noqa: E731
            ok_r, _ = tasa(a.values(), "success", pos)
            ok_g, _ = tasa(b.values(), "success", pos)
            ch_r, _ = tasa(a.values(), "collided")
            ch_g, _ = tasa(b.values(), "collided")
            pierde, gana, p = mcnemar(a, b)
            print(f"| {g} | {100 * ok_g:.1f} % | {100 * ch_g:.1f} % | {r} | {100 * ok_r:.1f} % | {100 * ch_r:.1f} % | "
                  f"{100 * (ok_g - ok_r):+.1f} | {pierde} / {gana} ({p:.2g}) |")
            if m == "octava" and g != "gps2":
                veredicto[g] = (100 * (ok_r - ok_g), 100 * ch_g)
    if veredicto:
        print("\n## Criterio (mejor modelo)\n")
        todo = True
        for g, (pierde, choques) in veredicto.items():
            ok = pierde < MAX_PIERDE and choques < MAX_CHOQUES
            todo &= ok
            print(f"- `{g}`: pierde {pierde:.1f} puntos (límite {MAX_PIERDE:g}) y choca en el {choques:.1f} % "
                  f"(límite {MAX_CHOQUES:g} %): **{'cumple' if ok else 'no cumple'}**.")
        print(f"\nEl resultado **{'se sostiene' if todo and len(veredicto) == 2 else 'no se sostiene'}** con errores de "
              "localización que duran.")


if __name__ == "__main__":
    main()
