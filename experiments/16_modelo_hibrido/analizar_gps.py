"""Parte D del experimento 16: el planificador con el error de localizacion declarado.

  uv run python experiments/16_modelo_hibrido/analizar_gps.py [--examen dev_set_v2] [--variantes pos ret pos_ret]

Por variante y condicion (`gps`, `gps_ambas`, `gps2` y `sensores`): maniobras posibles completadas y escenarios con
choque frente a la octava ronda, escenario a escenario. Despues, el criterio fijado en el README con `gps` y
`gps_ambas` juntas: "choca menos" (McNemar exacto sobre los choques, p < 0,05) y "no pierde maniobras" (como mucho
1 punto menos), y "no estropea" en `sensores` (el error declarado pero ausente; solo para las variantes con `pos`).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

CONDS = ["gps", "gps_ambas", "gps2", "sensores"]
NOMBRE = {"gps": "Errores de GPS", "gps_ambas": "Errores de GPS y dinámica desconocida", "gps2": "Errores de GPS ×2",
          "sensores": "Sin errores de GPS (declarados)"}
PIERDE, P_MAX, MARGEN_CH = 1.0, 0.05, 1.0  # criterio (README)


def pbin(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/modelo16")
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--variantes", nargs="+", default=["ret", "pos", "pos_ret"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = ROOT / args.raiz
    car = lambda m, c: raiz / m / c / f"exam_{args.examen}"  # noqa: E731
    ref = {c: A.medidas(car("octava", c)) for c in CONDS if (car("octava", c) / "episodes.csv").exists()}
    print(f"Conjunto: `{args.examen}`\n")
    print("| Variante | Condición | `octava` | Choques | Variante | Choques | Diferencia | Solo acierta la variante / "
          "solo la octava (p) | Solo choca la variante / solo la octava (p) | ms por decisión |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for v in args.variantes:
        for c in CONDS:
            if c not in ref or not (car(v, c) / "episodes.csv").exists():
                continue
            a, b = A.medidas(car(v, c)), ref[c]
            s1, s2, p = A.mcnemar(a["ep"], b["ep"])
            x, y, pc, dif_ch, sup = A.choques(a["ep"], b["ep"])
            res[v, c] = {"dif": a["ok"] - b["ok"], "s": (s1, s2), "ch": (x, y), "pc": pc, "sup": sup, "n": a["n"],
                         "ok": a["ok"], "cha": a["ch"]}
            print(f"| {v} | {c} ({NOMBRE[c]}) | {b['ok']:.1f} % (n = {b['n']}) | {b['ch']:.1f} % | {a['ok']:.1f} % | "
                  f"{a['ch']:.1f} % | {a['ok'] - b['ok']:+.1f} | {s1} / {s2} ({p:.2g}) | {x} / {y} ({pc:.2g}) | "
                  f"{a['ms']:.0f} |")
    print("\n## Criterio (`gps` y `gps_ambas` juntas)\n")
    cumplen = []
    for v in args.variantes:
        if (v, "gps") not in res or (v, "gps_ambas") not in res:
            print(f"- {v}: sin terminar.")
            continue
        x = sum(res[v, c]["ch"][0] for c in ("gps", "gps_ambas"))
        y = sum(res[v, c]["ch"][1] for c in ("gps", "gps_ambas"))
        s1 = sum(res[v, c]["s"][0] for c in ("gps", "gps_ambas"))
        s2 = sum(res[v, c]["s"][1] for c in ("gps", "gps_ambas"))
        n = sum(res[v, c]["n"] for c in ("gps", "gps_ambas"))
        dif = 100.0 * (s1 - s2) / n
        menos = x < y and pbin(x, y) < P_MAX
        no_pierde = dif >= -PIERDE
        txt = (f"- {v}: choques, solo la variante {x} / solo la octava {y} (p = {pbin(x, y):.2g}); maniobras {dif:+.1f} "
               f"puntos ({s1} / {s2}). Choca menos: **{'sí' if menos else 'no'}**. No pierde maniobras: "
               f"**{'sí' if no_pierde else 'no'}**.")
        estropea = False
        if "pos" in v:
            r = res.get(("pos", "sensores")) or res.get((v, "sensores"))
            if r is None:
                txt += " Falta `sensores`."
                estropea = True
            else:
                # con el conjunto de desarrollo, "no choca mas" es que no haya mas choques con p < 0,05; con el
                # examen, que el limite superior del 95 % quede por debajo de 1 punto
                mas = (r["ch"][0] > r["ch"][1] and r["pc"] < P_MAX) if args.examen.startswith("dev") else r["sup"] >= MARGEN_CH
                estropea = r["dif"] < -PIERDE or mas
                txt += (f" En `sensores`: {r['dif']:+.1f} puntos, choques {r['ch'][0]} / {r['ch'][1]} (límite "
                        f"{r['sup']:+.2f}). No estropea: **{'no' if estropea else 'sí'}**.")
        print(txt)
        if menos and no_pierde and not estropea:
            cumplen.append((x - y, len(v), v))
    print(f"\nCumple: **{min(cumplen)[2] if cumplen else 'ninguna'}**" + (f" (de {[c[2] for c in sorted(cumplen)]})"
                                                                         if len(cumplen) > 1 else "") + ".")


if __name__ == "__main__":
    main()
