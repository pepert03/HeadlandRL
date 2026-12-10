"""Experimento 15: politicas nuevas en la reserva del planificador.

  uv run python experiments/15_reserva/analizar.py                                  # conjunto de desarrollo
  uv run python experiments/15_reserva/analizar.py --examen eval_set_v2 --ganadora nov_lote
  uv run python experiments/15_reserva/analizar.py --replica                        # examen nuevo (eval_set_v3)

Con el conjunto de desarrollo (por defecto): por variante y condicion, maniobras posibles completadas, choques,
la comparacion escenario a escenario con `octava` (McNemar exacto) y los ms por decision; despues, la medida
(media de `base` y `ambas`) y la regla de eleccion fijada en el README. Con --examen eval_set_v2 y --ganadora,
el criterio de confirmacion frente a la octava ronda ya examinada (runs/robustez/octava). Con --replica, el
criterio de la replica en el examen nuevo (eval_set_v3) para `nov_peq` y `nov_lote`: "completa mas" (McNemar con
p < 0,025), "no choca mas" (limite superior del 95 % de la diferencia de choques por debajo de 1 punto) y "choca mas".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_robustez"))

from analizar import leer, mcnemar, tasa  # noqa: E402

VARIANTES = ["nov_lote", "nov_gan", "nov_ambas", "nov_peq"]
CRIT = ["base", "ambas"]
SECUND = ["nivel0", "nivel1", "sensores", "reservada"]
EMPATE, PASO, CHOQUES, MS_MAX = 0.5, 1.5, 0.5, 500.0  # eleccion (README)
GANA, PIERDE, P_MAX = 1.5, 1.0, 0.05  # confirmacion (README)
REPLICA = ["nov_peq", "nov_lote"]  # candidatas de la replica, la preferida primero (menos politicas)
P_REPLICA, MARGEN_CH, P_CHOCA = 0.025, 1.0, 0.05  # replica (README)
pos = lambda r: int(r["feasible"]) == 1  # noqa: E731


def choques(a: dict, b: dict) -> tuple[int, int, float, float, float]:
    """Choques de a frente a b, escenario a escenario y sobre todos los escenarios comunes: (solo choca a, solo
    choca b, p exacta de dos colas, diferencia en puntos, limite superior unilateral del 95 % de la diferencia)."""
    ids = [i for i in a if i in b]
    x = sum(int(a[i]["collided"]) and not int(b[i]["collided"]) for i in ids)
    y = sum(int(b[i]["collided"]) and not int(a[i]["collided"]) for i in ids)
    n, m = len(ids), x + y
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1.0
    dif = (x - y) / n
    et = math.sqrt(max(m - (x - y) ** 2 / n, 0.0)) / n
    return x, y, p, 100 * dif, 100 * (dif + 1.645 * et)


def carpeta(raiz: Path, nombre: str, cond: str, examen: str) -> Path | None:
    """Carpeta del examen; la octava en el examen de verdad esta en runs/robustez."""
    for base in (raiz, ROOT / "runs/robustez"):
        d = base / nombre / cond / f"exam_{examen}"
        if (d / "episodes.csv").exists():
            return d
    return None


def n_politicas(d: Path) -> int:
    """Politicas de la reserva, contadas en la especificacion del modelo (como `maestros` del experimento 10)."""
    if not (d / "summary.json").exists():
        return 0  # sin el resumen no se sabe (se muestra 0)
    spec = json.loads((d / "summary.json").read_text())["meta"]["model"]
    kw = dict(p.split("=", 1) for p in spec.split(":")[2:])
    partes = kw.get("maestros", "propio").split("+")
    n = 1 + (9 if partes[0] == "todos" else 0) + 10 * len(partes[1:])
    return n + (len(kw["extra"].split("+")) if kw.get("extra") else 0)


def medidas(d: Path) -> dict:
    ep = leer(d / "episodes.csv")
    ok, n = tasa(ep.values(), "success", pos)
    ch, _ = tasa(ep.values(), "collided")
    ms = [float(r["ms_plan"]) for r in ep.values() if r.get("ms_plan") not in (None, "")]
    return {"ep": ep, "ok": 100 * ok, "n": n, "ch": 100 * ch, "ms": sum(ms) / max(len(ms), 1), "pol": n_politicas(d)}


def por_tramos(a: dict, b: dict) -> str:
    """Exito de a y de b por tramos de la maniobra de referencia (1, 2, 3, 4-5)."""
    out = []
    for nombre, tr in (("1", (1,)), ("2", (2,)), ("3", (3,)), ("4 o 5", (4, 5))):
        ids = [i for i in a if i in b and pos(a[i]) and int(float(a[i]["ref_segments"])) in tr]
        if ids:
            fa = 100 * sum(int(a[i]["success"]) for i in ids) / len(ids)
            fb = 100 * sum(int(b[i]["success"]) for i in ids) / len(ids)
            out.append(f"{nombre} tramos (n = {len(ids)}): {fa:.1f} % frente a {fb:.1f} %")
    return "; ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/reserva15")
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--ganadora", default=None, help="con el examen de verdad: la variante elegida")
    ap.add_argument("--replica", action="store_true", help="criterio de la replica (por defecto, en eval_set_v3)")
    args = ap.parse_args()
    if args.replica and args.examen == "dev_set_v2":
        args.examen = "eval_set_v3"
    sys.stdout.reconfigure(encoding="utf-8")
    raiz = ROOT / args.raiz
    confirmar = args.ganadora is not None
    variantes = REPLICA if args.replica else [args.ganadora] if confirmar else VARIANTES
    conds = CRIT + (SECUND if confirmar or args.replica else [])
    datos: dict = {}
    for nombre in ["octava"] + variantes:
        for c in conds:
            d = carpeta(raiz, nombre, c, args.examen)
            if d is not None:
                datos[nombre, c] = medidas(d)
    if not datos:
        print(f"no hay resultados de {args.examen} en {raiz}")
        return
    print(f"Conjunto: `{args.examen}`\n")
    print("| Variante | Políticas | Condición | Completadas | Choques | Frente a `octava` | "
          "Solo acierta la variante / solo la octava (p) | ms por decisión |")
    print("|---|---|---|---|---|---|---|---|")
    for nombre in ["octava"] + variantes:
        for c in conds:
            m = datos.get((nombre, c))
            if m is None:
                continue
            ref = datos.get(("octava", c))
            cmp, mc = "–", "–"
            if nombre != "octava" and ref is not None:
                solo_v, solo_o, p = mcnemar(m["ep"], ref["ep"])
                cmp, mc = f"{m['ok'] - ref['ok']:+.1f}", f"{solo_v} / {solo_o} ({p:.2g})"
            print(f"| {nombre} | {m['pol']} | {c} | {m['ok']:.1f} % (n = {m['n']}) | {m['ch']:.1f} % | {cmp} | {mc} | "
                  f"{m['ms']:.0f} |")

    def completa(nombre: str) -> bool:
        return all((nombre, c) in datos for c in CRIT)

    if not completa("octava"):
        print("\nFalta `octava` en `base` o `ambas`: no se aplica ninguna regla.")
        return
    if args.replica:
        print("\n## Choques, escenario a escenario (todos los escenarios)\n")
        print("| Variante | Condición | Solo choca la variante / solo la octava (p) | Diferencia | Límite superior del 95 % |")
        print("|---|---|---|---|---|")
        ch = {}
        for g in REPLICA:
            for c in conds:
                if (g, c) in datos and ("octava", c) in datos:
                    ch[g, c] = choques(datos[g, c]["ep"], datos["octava", c]["ep"])
                    x, y, p, dif, sup = ch[g, c]
                    print(f"| {g} | {c} | {x} / {y} ({p:.2g}) | {dif:+.2f} puntos | {sup:+.2f} puntos |")
        print("\n## Criterio de la réplica\n")
        cumplen = []
        for g in REPLICA:
            if not completa(g):
                print(f"- {g}: sin terminar.")
                continue
            dif = {c: datos[g, c]["ok"] - datos["octava", c]["ok"] for c in CRIT}
            pv = {c: mcnemar(datos[g, c]["ep"], datos["octava", c]["ep"])[2] for c in CRIT}
            mas = any(dif[c] >= GANA and pv[c] < P_REPLICA and dif[o] >= -PIERDE for c, o in (CRIT, CRIT[::-1]))
            no_choca = all(ch[g, c][4] < MARGEN_CH for c in CRIT)
            choca = any(ch[g, c][0] > ch[g, c][1] and ch[g, c][2] < P_CHOCA for c in CRIT)
            if mas and no_choca:
                cumplen.append(g)
            print(f"- {g}: `base` {dif['base']:+.1f} (p = {pv['base']:.2g}), `ambas` {dif['ambas']:+.1f} "
                  f"(p = {pv['ambas']:.2g}). Completa más: **{'sí' if mas else 'no'}**. No choca más: "
                  f"**{'sí' if no_choca else 'no'}** (límites {ch[g, 'base'][4]:+.2f} y {ch[g, 'ambas'][4]:+.2f}; "
                  f"margen {MARGEN_CH}). Choca más: **{'sí' if choca else 'no'}**. Por tramos en `base` ({g} frente "
                  f"a octava): {por_tramos(datos[g, 'base']['ep'], datos['octava', 'base']['ep'])}.")
        print(f"\nSe adopta: **{cumplen[0] if cumplen else 'ninguna'}**.")
        return
    if confirmar:
        g = args.ganadora
        if not completa(g):
            print(f"\nFalta `{g}` en `base` o `ambas`.")
            return
        print("\n## Criterio de confirmación\n")
        dif, pv, mas_ch = {}, {}, {}
        for c in CRIT:
            m, ref = datos[g, c], datos["octava", c]
            dif[c] = m["ok"] - ref["ok"]
            pv[c] = mcnemar(m["ep"], ref["ep"])[2]
            mas_ch[c] = m["ch"] - ref["ch"]
            print(f"- `{c}`: {dif[c]:+.1f} puntos (p = {pv[c]:.3g}); choques {mas_ch[c]:+.1f} puntos. "
                  f"Por tramos ({g} frente a octava): {por_tramos(m['ep'], ref['ep'])}.")
        gana = any(dif[c] >= GANA and pv[c] < P_MAX and dif[o] >= -PIERDE for c, o in (CRIT, CRIT[::-1]))
        limpio = all(mas_ch[c] <= CHOQUES for c in CRIT)
        print(f"\nMejora al planificador: **{'sí' if gana and limpio else 'no'}**"
              + ("" if limpio or not gana else " (gana, pero choca más de lo admitido)") + ".")
        return
    print("\n## Elección (media de `base` y `ambas`)\n")
    ref = sum(datos["octava", c]["ok"] for c in CRIT) / 2
    print(f"- octava: {ref:.1f} %")
    cand = []
    for nombre in VARIANTES:
        if not completa(nombre):
            print(f"- {nombre}: sin terminar.")
            continue
        med = sum(datos[nombre, c]["ok"] for c in CRIT) / 2
        mas_ch = max(datos[nombre, c]["ch"] - datos["octava", c]["ch"] for c in CRIT)
        ms = max(datos[nombre, c]["ms"] for c in CRIT)
        cand.append((nombre, med, datos[nombre, "base"]["pol"], mas_ch, ms))
        print(f"- {nombre}: {med:.1f} % ({med - ref:+.1f}); choques como mucho {mas_ch:+.1f} puntos; "
              f"{ms:.0f} ms por decisión.")
    if len(cand) < len(VARIANTES):
        print("\nFaltan variantes: todavía no se elige.")
        return
    mejor = max(c[1] for c in cand)
    g = min((c for c in cand if mejor - c[1] < EMPATE), key=lambda c: (c[2], -c[1]))
    pasa = g[1] - ref >= PASO and g[3] <= CHOQUES and g[4] < MS_MAX
    print(f"\nGanadora: **{g[0]}** ({g[1]:.1f} %, {g[2]} políticas). Pasa al examen: **{'sí' if pasa else 'no'}** "
          f"({g[1] - ref:+.1f} puntos sobre octava; hacen falta {PASO}).")
    peq = next(c for c in cand if c[0] == "nov_peq")
    bastan = ref - peq[1] <= PASO and peq[3] <= CHOQUES
    print(f"¿Bastan 21 políticas? **{'sí' if bastan else 'no'}** (`nov_peq` queda a {peq[1] - ref:+.1f} puntos de octava).")


if __name__ == "__main__":
    main()
