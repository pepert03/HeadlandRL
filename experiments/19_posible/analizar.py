"""Experimento 19, parte B: aplica las reglas del README a `lar_lote` con el modelo de lo posible.

  uv run python experiments/19_posible/analizar.py                                 # conjuntos de desarrollo
  uv run python experiments/19_posible/analizar.py --confirmar pos_qv              # examen eval_set_v5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun_examen import choques, exito, leer, limite_sup, pares, pbin  # noqa: E402

RAICES = ("runs/posible19", "runs/reserva17", "runs/reserva15", "runs/modelo16")
VARIANTES = ["pos_q", "pos_qv", "pos_v", "pos_v4", "pos_v3", "pos_qv3"]  # las tres ultimas, segunda tanda
TANDA2 = VARIANTES[3:]
BORDE, DEV = "dev_borde_v1", "dev_set_v2"


def media(d: dict, campo: str, posibles: bool) -> float:
    v = [float(r[campo]) for r in d.values() if bool(int(r["feasible"])) == posibles and r.get(campo, "") != ""]
    return sum(v) / max(len(v), 1)


def confirmar(v: str, ex: str) -> None:
    print(f"`{ex}`: `{v}` frente a la octava.\n")
    print("| Condición | `octava` | Variante | Diferencia | Solo acierta la variante / solo la octava (p) | Choques | "
          "Solo choca la variante / solo la octava | Límite del 95 % |")
    print("|---|---|---|---|---|---|---|---|")
    res = {}
    for c in ("base", "ambas", "nivel0", "nivel1", "sensores", "reservada"):
        a, o = leer(v, c, ex, RAICES), leer("octava", c, ex, RAICES)
        if a is None or o is None:
            continue
        x, y = pares(a, o, "success", solo_posibles=True)
        cx, cy = pares(a, o, "collided")
        res[c] = (exito(a) - exito(o), pbin(x, y), limite_sup(a, o))
        print(f"| `{c}` | {exito(o):.1f} % | {exito(a):.1f} % | {res[c][0]:+.1f} | {x} / {y} ({pbin(x, y):.2g}) | "
              f"{choques(o):.1f} → {choques(a):.1f} % | {cx} / {cy} | {res[c][2]:+.2f} |")
    if {"base", "ambas"} <= set(res):
        b, a = res["base"], res["ambas"]
        mas = ((b[0] >= 1.5 and b[1] < 0.05 and a[0] >= -1.0) or (a[0] >= 1.5 and a[1] < 0.05 and b[0] >= -1.0))
        seg = b[2] < 1.0 and a[2] < 1.0
        print(f"\n- **Completa más:** {'sí' if mas else 'no'}. **No choca más:** {'sí' if seg else 'no'} "
              f"(límites {b[2]:+.2f} y {a[2]:+.2f}; margen 1).")
        print(f"- **Veredicto: {'pasa a ser el mejor modelo (novena ronda)' if mas and seg else 'no se adopta'}.**")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmar")
    ap.add_argument("--examen", default="eval_set_v5")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.confirmar:
        confirmar(args.confirmar, args.examen)
        return
    oct_b, lar_b = leer("octava", "ambas", BORDE, RAICES), leer("lar_lote", "ambas", BORDE, RAICES)
    lar_dev = sum(exito(leer("lar_lote", c, DEV, RAICES)) for c in ("base", "ambas")) / 2
    imp = lambda d: sum(int(r["collided"]) for r in d.values() if not int(r["feasible"]))  # noqa: E731
    print("| Modelo | Imposibles con choque (`ambas`) | Frente a `lar_lote` (p) | Frente a la octava (p) | "
          "Posibles completadas en `dev_borde_v1` (`ambas` / `base`) | `dev_set_v2` (media) | Probabilidad media: "
          "posibles / imposibles | Decisiones con veto |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| `octava` | {imp(oct_b)} | | | {exito(oct_b):.1f} / {exito(leer('octava', 'base', BORDE, RAICES)):.1f} % | "
          f"{sum(exito(leer('octava', c, DEV, RAICES)) for c in ('base', 'ambas')) / 2:.1f} % | | |")
    print(f"| `lar_lote` | {imp(lar_b)} | | | {exito(lar_b):.1f} / {exito(leer('lar_lote', 'base', BORDE, RAICES)):.1f} % | "
          f"{lar_dev:.1f} % | | |")
    validas = []
    for v in VARIANTES:
        B = {c: leer(v, c, BORDE, RAICES) for c in ("base", "ambas")}
        D = {c: leer(v, c, DEV, RAICES) for c in ("base", "ambas")}
        if any(d is None for d in list(B.values()) + list(D.values())):
            print(f"| `{v}` | faltan resultados | | | | | | |")
            continue
        xl, yl = pares(B["ambas"], lar_b, "collided", solo_imposibles=True)
        xo, yo = pares(B["ambas"], oct_b, "collided", solo_imposibles=True)
        dev = (exito(D["base"]) + exito(D["ambas"])) / 2
        quita = xl < yl and pbin(xl, yl) < 0.05 and not (xo > yo and pbin(xo, yo) < 0.05)
        barata = dev >= lar_dev - 1.0
        print(f"| `{v}` | {imp(B['ambas'])} | {xl} / {yl} ({pbin(xl, yl):.2g}) | {xo} / {yo} ({pbin(xo, yo):.2g}) | "
              f"{exito(B['ambas']):.1f} / {exito(B['base']):.1f} % | {dev:.1f} % | "
              f"{media(B['ambas'], 'p_posible', True):.2f} / {media(B['ambas'], 'p_posible', False):.2f} | "
              f"{100 * media(B['ambas'], 'frac_veto', True):.0f} % / {100 * media(B['ambas'], 'frac_veto', False):.0f} % |")
        if quita and barata:
            validas.append((dev, v))
    print("\nFrente a otro modelo: escenarios imposibles en los que solo choca la variante / solo el otro.\n")
    if validas:
        mejor = max(d for d, _ in validas)
        elegida = next(v for v in VARIANTES if any(w == v and d >= mejor - 0.5 for d, w in validas))
        print(f"**Valen: {', '.join(f'`{v}`' for _, v in validas)}. Elegida: `{elegida}`. Pasa al examen `eval_set_v5`.**")
    else:
        print("**Ninguna variante vale: resultado negativo, ningún examen se toca.**")


if __name__ == "__main__":
    main()
