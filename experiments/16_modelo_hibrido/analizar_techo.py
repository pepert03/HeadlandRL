"""Parte A del experimento 16: el techo de un modelo interno perfecto.

  uv run python experiments/16_modelo_hibrido/analizar_techo.py [--raiz runs/modelo16] [--examen dev_set_v2]

Compara la octava ronda con la octava que imagina con el vehiculo real y toda su dinamica (`techo=1`), escenario a
escenario: maniobras posibles completadas y choques (McNemar exacto), por condicion. Aplica el criterio fijado en
el README: "hay margen" si el techo gana al menos 1,5 puntos con p < 0,05 o choca en menos escenarios con p < 0,05.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

CONDS = ["base", "reservada", "reservada15", "reservada2", "ambas"]
NOMBRE = {"base": "Perturbaciones medias", "reservada": "Dinámica desconocida ×1", "reservada15": "×1,5",
          "reservada2": "×2", "ambas": "×1 y ruido de sensores"}
GANA, P_MAX = 1.5, 0.05  # criterio (README)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/modelo16")
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--ref", default="octava")
    ap.add_argument("--modelo", default="techo")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = ROOT / args.raiz
    print(f"Conjunto: `{args.examen}`\n")
    print(f"| Condición | `{args.ref}` | Choques | `{args.modelo}` | Choques | Diferencia | Solo acierta `{args.modelo}` / "
          f"solo `{args.ref}` (p) | Solo choca `{args.modelo}` / solo `{args.ref}` (p) | 4 o 5 tramos | Hay margen |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    margen = {}
    for c in CONDS:
        fa, fb = (raiz / m / c / f"exam_{args.examen}" for m in (args.modelo, args.ref))
        if not (fa / "episodes.csv").exists() or not (fb / "episodes.csv").exists():
            print(f"| {c} | sin terminar | | | | | | | | |")
            continue
        a, b = A.medidas(fa), A.medidas(fb)
        s1, s2, p = A.mcnemar(a["ep"], b["ep"])
        x, y, pc, _, _ = A.choques(a["ep"], b["ep"])
        dif = a["ok"] - b["ok"]
        ids = [i for i in a["ep"] if i in b["ep"] and A.pos(a["ep"][i]) and int(float(a["ep"][i]["ref_segments"])) >= 4]
        largo = "–"
        if ids:
            largo = (f"{100 * sum(int(a['ep'][i]['success']) for i in ids) / len(ids):.1f} % frente a "
                     f"{100 * sum(int(b['ep'][i]['success']) for i in ids) / len(ids):.1f} %")
        margen[c] = (dif >= GANA and p < P_MAX) or (x < y and pc < P_MAX)
        print(f"| {c} ({NOMBRE[c]}) | {b['ok']:.1f} % (n = {b['n']}) | {b['ch']:.1f} % | {a['ok']:.1f} % | {a['ch']:.1f} % | "
              f"{dif:+.1f} | {s1} / {s2} ({p:.2g}) | {x} / {y} ({pc:.2g}) | {largo} | {'sí' if margen[c] else 'no'} |")
    if len(margen) < len(CONDS):
        print("\nFaltan condiciones: todavía no se aplica el criterio.")
        return
    print("\n## Criterio\n")
    if margen["reservada"] or margen["ambas"]:
        print("Hay margen con la dinámica desconocida de siempre (`reservada` o `ambas`): el objetivo de las partes B "
              "y C es recuperar al menos la mitad en esas condiciones.")
    elif margen["reservada15"] or margen["reservada2"]:
        print("Solo hay margen con dinámica desconocida más fuerte (×1,5 o ×2): la vía 1 se mide como aguante ante "
              "una dinámica más fuerte.")
    else:
        print("No hay margen en ninguna condición: en este simulador el modelo de la dinámica no es lo que limita.")


if __name__ == "__main__":
    main()
