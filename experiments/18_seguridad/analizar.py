"""Experimento 18: aplica las reglas del README a las variantes de la base aprendida solo en los actuadores.

  uv run python experiments/18_seguridad/analizar.py                              # conjunto de desarrollo
  uv run python experiments/18_seguridad/analizar.py --confirmar hiba             # examen eval_set_v3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun_examen import choques, exito, juntar, leer, limite_sup, pares, pbin  # noqa: E402

RAICES = ("runs/modelo18", "runs/modelo16", "runs/reserva15", "runs/reserva17")
CONDS = ["base", "reservada", "reservada15", "reservada2", "ambas"]
FUERTE, NORMAL = ["reservada15", "reservada2"], ["base", "reservada", "ambas"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmar", help="variante elegida: se compara en el examen")
    ap.add_argument("--examen", default="eval_set_v3")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ex = args.examen if args.confirmar else "dev_set_v2"
    variantes = [args.confirmar] if args.confirmar else ["hiba", "hibt", "hibc"]
    O = {c: leer("octava", c, ex, RAICES) for c in CONDS}
    if any(v is None for v in O.values()):
        print("faltan resultados de la octava:", [c for c, v in O.items() if v is None])
        return
    n = len(O["base"])
    print(f"`{ex}`: {n} escenarios, {sum(int(r['feasible']) for r in O['base'].values())} posibles.\n")
    print("| Condición | `octava` | " + " | ".join(f"`{v}`" for v in variantes) + " |")
    print("|---|---|" + "---|" * len(variantes))
    V = {v: {c: leer(v, c, ex, RAICES) for c in CONDS} for v in variantes}
    for c in CONDS:
        fila = f"| `{c}` | {exito(O[c]):.1f} % ({choques(O[c]):.1f} %) |"
        for v in variantes:
            d = V[v][c]
            if d is None:
                fila += " – |"
                continue
            x, y = pares(d, O[c], "success", solo_posibles=True)
            cx, cy = pares(d, O[c], "collided")
            fila += (f" {exito(d) - exito(O[c]):+.1f} (p = {pbin(x, y):.2g}); choques {choques(d):.1f} %, "
                     f"{cx} / {cy} (p = {pbin(cx, cy):.2g}) |")
        print(fila)
    print("\nEn cada celda: diferencia de maniobras completadas frente a la octava; escenarios con choque, y solo "
          "choca la variante / solo la octava.\n")
    validas = []
    for v in variantes:
        if any(V[v][c] is None for c in CONDS):
            print(f"- `{v}`: faltan condiciones.")
            continue
        cx, cy = pares(juntar(*[V[v][c] for c in FUERTE]), juntar(*[O[c] for c in FUERTE]), "collided")
        seguridad = cx < cy and pbin(cx, cy) < 0.05
        peor = min(exito(V[v][c]) - exito(O[c]) for c in CONDS)
        if args.confirmar:
            lim = {c: limite_sup(V[v][c], O[c]) for c in NORMAL}
            normal = all(x < 1.0 for x in lim.values())
            txt = "límite del 95 % de los choques de más: " + ", ".join(f"`{c}` {x:+.2f}" for c, x in lim.items())
        else:
            mal = [c for c in NORMAL if (lambda p: p[0] > p[1] and pbin(*p) < 0.05)(pares(V[v][c], O[c], "collided"))]
            normal = not mal
            txt = "no choca más en lo normal" if normal else f"choca más en {mal}"
        ok = seguridad and peor >= -1.0 and normal
        print(f"- `{v}`: con ×1,5 y ×2 juntas, solo choca la variante / solo la octava {cx} / {cy} "
              f"(p = {pbin(cx, cy):.2g}) → {'recupera' if seguridad else 'no recupera'} la seguridad; peor diferencia "
              f"de maniobras {peor:+.1f}; {txt}. **{'Cumple' if ok else 'No cumple'}.**")
        if ok:
            validas.append((cy - cx, v))
    if not args.confirmar:
        validas = [(q, v) for q, v in validas if v != "hibc"]  # hibc es la referencia del experimento 16
        if validas:
            validas.sort(key=lambda t: (-t[0], t[1] != "hiba"))
            print(f"\n**Pasa al examen: `{validas[0][1]}`.**")
        else:
            print("\n**Ninguna variante cumple: resultado negativo, el examen no se toca.**")


if __name__ == "__main__":
    main()
