"""Parte B del experimento 14: el planificador sin politicas aprendidas (`sinpol`) frente al mejor modelo (`octava`).

  uv run python experiments/14_cimientos/analizar_sinpol.py [--raiz runs/robustez] [--examen eval_set_v2]

Por condicion: maniobras posibles completadas y choques de cada uno, la comparacion escenario a escenario
(McNemar exacto) y lo que cuesta decidir (ms por decision, segundos de Hybrid A* por episodio, replanificaciones).
Criterio (README, fijado antes de examinar), con `base` y `ambas`: a 3 puntos o menos en las dos, las politicas
aprendidas no hacen falta para el resultado; a 10 o mas en alguna, la reserva aprendida esta justificada.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_robustez"))

from analizar import leer, mcnemar, tasa  # noqa: E402

CONDS = ["base", "ambas", "nivel0", "nivel1", "sensores", "reservada", "gps", "gps_ambas"]
CERCA, LEJOS = 3.0, 10.0


def media(rows, col) -> float:
    v = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
    return sum(v) / len(v) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/robustez")
    ap.add_argument("--examen", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = ROOT / args.raiz
    print("| Condición | Sin políticas | Choques | Octava ronda | Choques | Diferencia | Solo acierta la octava / solo "
          "sin políticas (p) | ms por decisión | Hybrid A* por episodio (s) | Replanificaciones |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    dif = {}
    pos = lambda x: int(x["feasible"]) == 1  # noqa: E731
    for c in CONDS:
        fa, fb = (raiz / m / c / f"exam_{args.examen}" / "episodes.csv" for m in ("sinpol", "octava"))
        if not fa.exists():
            continue
        a = leer(fa)
        ok_a, n = tasa(a.values(), "success", pos)
        ch_a, _ = tasa(a.values(), "collided")
        coste = f"{media(a.values(), 'ms_plan'):.0f} | {media(a.values(), 's_astar'):.0f} | {media(a.values(), 'replans'):.1f}"
        if not fb.exists():
            print(f"| {c} | {100 * ok_a:.1f} % (n = {n}) | {100 * ch_a:.1f} % | – | – | – | – | {coste} |")
            continue
        b = leer(fb)
        ok_b, _ = tasa(b.values(), "success", pos)
        ch_b, _ = tasa(b.values(), "collided")
        solo_b, solo_a, p = mcnemar(b, a)  # (solo acierta la octava, solo acierta sinpol)
        dif[c] = 100 * (ok_b - ok_a)
        print(f"| {c} | {100 * ok_a:.1f} % (n = {n}) | {100 * ch_a:.1f} % | {100 * ok_b:.1f} % | {100 * ch_b:.1f} % | "
              f"{-dif[c]:+.1f} | {solo_b} / {solo_a} ({p:.2g}) | {coste} |")
    if "base" in dif and "ambas" in dif:
        peor = max(dif["base"], dif["ambas"])
        if peor <= CERCA:
            v = "las políticas aprendidas **no hacen falta** para el resultado (queda a 3 puntos o menos en las dos)"
        elif peor >= LEJOS:
            v = "la reserva aprendida **está justificada** (queda a 10 puntos o más en alguna)"
        else:
            v = "las políticas **aportan, pero menos de lo que parecía** (entre 3 y 10 puntos)"
        print(f"\nCriterio: sin políticas queda a {dif['base']:.1f} puntos en `base` y a {dif['ambas']:.1f} en `ambas`: {v}.")
    else:
        print("\nFaltan `base` o `ambas` (de sinpol o de la octava): todavía no se aplica el criterio.")


if __name__ == "__main__":
    main()
