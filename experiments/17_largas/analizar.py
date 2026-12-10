"""Experimento 17: politicas entrenadas a proposito para las maniobras largas, en la reserva del planificador.

  uv run python experiments/17_largas/analizar.py [--examen dev_set_v2]

Con el conjunto de desarrollo: cada reserva con `E_pert_largas` frente a la misma sin ellas y frente a la octava
(maniobras posibles completadas, choques, y lo mismo solo en las de 4 o 5 tramos), la pregunta del experimento
("las politicas largas ayudan"), la regla de eleccion y el paso al examen, como se fijaron en el README. Tambien
las politicas solas (sin planificador), si estan evaluadas.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

PAREJAS = {"lar_oct": "octava", "lar_lote": "nov_lote", "lar_peq": "nov_peq"}
CRIT = ["base", "ambas"]
EMPATE, PASO, P_MAX = 0.5, 1.5, 0.05


def pbin(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def cargar(nombre: str, cond: str, examen: str) -> dict | None:
    for raiz in ("runs/reserva17", "runs/reserva15", "runs/modelo16", "runs/robustez"):
        d = ROOT / raiz / nombre / cond / f"exam_{examen}"
        if (d / "episodes.csv").exists():
            return A.medidas(d)
    return None


def largos(a: dict, b: dict) -> tuple[int, int, int, float, float]:
    """En los escenarios de 4 o 5 tramos: (solo acierta a, solo acierta b, n, exito de a, exito de b)."""
    ids = [i for i in a if i in b and A.pos(a[i]) and int(float(a[i]["ref_segments"])) >= 4]
    sa = sum(int(a[i]["success"]) and not int(b[i]["success"]) for i in ids)
    sb = sum(int(b[i]["success"]) and not int(a[i]["success"]) for i in ids)
    n = max(len(ids), 1)
    return sa, sb, len(ids), 100 * sum(int(a[i]["success"]) for i in ids) / n, 100 * sum(int(b[i]["success"]) for i in ids) / n


def solas(examen: str) -> None:
    """Las politicas solas en `base`: exito total y en maniobras de 4 o 5 tramos, media de las repeticiones."""
    from scipy import stats

    res = {}
    for cond in ("E_pert_gan_lote", "E_pert_largas"):
        tot, lar = [], []
        for k in range(10):
            f = ROOT / "runs/reserva17/oraculos" / cond / f"seed_{k}" / "base" / f"exam_{examen}" / "episodes.csv"
            if not f.exists():
                continue
            rows = [r for r in csv.DictReader(open(f, newline="")) if int(r["feasible"])]
            tot.append(100 * np.mean([int(r["success"]) for r in rows]))
            lar.append(100 * np.mean([int(r["success"]) for r in rows if int(float(r["ref_segments"])) >= 4]))
        if tot:
            res[cond] = (np.array(tot), np.array(lar))
    if len(res) < 2:
        return
    print("\n## Las políticas solas (sin planificador), `base`\n")
    print("| Políticas | Rep. | Completadas | En maniobras de 4 o 5 tramos |")
    print("|---|---|---|---|")
    for cond, (t, l) in res.items():
        print(f"| `{cond}` | {len(t)} | {t.mean():.1f} ± {t.std(ddof=1):.1f} % | {l.mean():.1f} ± {l.std(ddof=1):.1f} % |")
    a, b = res["E_pert_largas"], res["E_pert_gan_lote"]
    print(f"\nDiferencia: total {a[0].mean() - b[0].mean():+.1f} (p = {stats.ttest_ind(a[0], b[0], equal_var=False).pvalue:.3g}); "
          f"4 o 5 tramos {a[1].mean() - b[1].mean():+.1f} (p = {stats.ttest_ind(a[1], b[1], equal_var=False).pvalue:.3g}).")


def confirmar(v: str, examen: str) -> None:
    """Criterio de confirmacion (README): la elegida frente a la octava en el examen nuevo."""
    conds = CRIT + ["nivel0", "nivel1", "sensores", "reservada"]
    print(f"Conjunto: `{examen}`\n")
    print(f"| Condición | `octava` | Choques | `{v}` | Choques | Diferencia | Solo acierta `{v}` / solo `octava` (p) | "
          f"Solo choca `{v}` / solo `octava` (p) | Límite superior del 95 % de los choques | "
          f"4 o 5 tramos: `{v}` / `octava` | ms por decisión |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    r = {}
    for c in conds:
        a, o = cargar(v, c, examen), cargar("octava", c, examen)
        if a is None or o is None:
            print(f"| {c} | sin terminar | | | | | | | | | |")
            continue
        s1, s2, p = A.mcnemar(a["ep"], o["ep"])
        x, y, pc, _, sup = A.choques(a["ep"], o["ep"])
        la = largos(a["ep"], o["ep"])
        r[c] = (a["ok"] - o["ok"], p, sup)
        print(f"| {c} | {o['ok']:.1f} % (n = {o['n']}) | {o['ch']:.1f} % | {a['ok']:.1f} % | {a['ch']:.1f} % | "
              f"{a['ok'] - o['ok']:+.1f} | {s1} / {s2} ({p:.2g}) | {x} / {y} ({pc:.2g}) | {sup:+.2f} | "
              f"{la[3]:.1f} % / {la[4]:.1f} % (n = {la[2]}) | {a['ms']:.0f} frente a {o['ms']:.0f} |")
    if not all(c in r for c in CRIT):
        print("\nFaltan `base` o `ambas`: todavía no se aplica el criterio.")
        return
    mas = any(r[c][0] >= PASO and r[c][1] < P_MAX and r[o][0] >= -1.0 for c, o in (CRIT, CRIT[::-1]))
    no_choca = all(r[c][2] < 1.0 for c in CRIT)
    print("\n## Criterio de confirmación\n")
    print(f"- Completa más: **{'sí' if mas else 'no'}** (`base` {r['base'][0]:+.1f}, p = {r['base'][1]:.2g}; "
          f"`ambas` {r['ambas'][0]:+.1f}, p = {r['ambas'][1]:.2g}).")
    print(f"- No choca más: **{'sí' if no_choca else 'no'}** (límites {r['base'][2]:+.2f} y {r['ambas'][2]:+.2f}; margen 1).")
    print(f"\nSe adopta como mejor modelo: **{'sí' if mas and no_choca else 'no'}**.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--confirmar", default=None, help="variante elegida: criterio de confirmacion en el examen nuevo")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.confirmar:
        confirmar(args.confirmar, args.examen)
        return
    D = {(n, c): cargar(n, c, args.examen) for n in list(PAREJAS) + list(PAREJAS.values()) for c in CRIT}
    print(f"Conjunto: `{args.examen}`\n")
    print("| Variante | Políticas | Condición | Completadas | Choques | Frente a la misma sin largas | 4 o 5 tramos: con / sin "
          "(solo con / solo sin) | Frente a `octava` | Solo choca la variante / solo la octava (p) |")
    print("|---|---|---|---|---|---|---|---|---|")
    sa = sb = 0
    for v, par in PAREJAS.items():
        for c in CRIT:
            a, b, o = D[v, c], D[par, c], D["octava", c]
            if a is None or b is None or o is None:
                print(f"| {v} | | {c} | sin terminar | | | | | |")
                continue
            la = largos(a["ep"], b["ep"])
            sa, sb = sa + la[0], sb + la[1]
            x, y, pc, _, _ = A.choques(a["ep"], o["ep"])
            print(f"| {v} | {a['pol']} | {c} | {a['ok']:.1f} % | {a['ch']:.1f} % | {a['ok'] - b['ok']:+.1f} | "
                  f"{la[3]:.1f} % / {la[4]:.1f} % ({la[0]} / {la[1]}, n = {la[2]}) | {a['ok'] - o['ok']:+.1f} | "
                  f"{x} / {y} ({pc:.2g}) |")
    if any(D[k] is None for k in D):
        print("\nFaltan resultados: todavía no se aplica ninguna regla.")
        solas(args.examen)
        return
    print(f"\n## ¿Ayudan las políticas largas?\n\nEn maniobras de 4 o 5 tramos, las tres parejas y las dos condiciones juntas: "
          f"solo acierta la reserva con largas {sa} / solo la misma sin ellas {sb} (p = {pbin(sa, sb):.2g}). "
          f"**{'Sí' if sa > sb and pbin(sa, sb) < P_MAX else 'No'}**.")
    print("\n## Elección (media de `base` y `ambas`)\n")
    ref = sum(D["octava", c]["ok"] for c in CRIT) / 2
    print(f"- octava: {ref:.1f} %; nov_lote: {sum(D['nov_lote', c]['ok'] for c in CRIT) / 2:.1f} %; "
          f"nov_peq: {sum(D['nov_peq', c]['ok'] for c in CRIT) / 2:.1f} %")
    cand = []
    for v in PAREJAS:
        med = sum(D[v, c]["ok"] for c in CRIT) / 2
        choca = any((lambda k: k[0] > k[1] and k[2] < P_MAX)(A.choques(D[v, c]["ep"], D["octava", c]["ep"])) for c in CRIT)
        cand.append((v, med, D[v, "base"]["pol"], choca))
        print(f"- {v}: {med:.1f} % ({med - ref:+.1f} sobre octava); choca más: {'sí' if choca else 'no'}.")
    mejor = max(c[1] for c in cand)
    g = min((c for c in cand if mejor - c[1] < EMPATE), key=lambda c: (c[2], -c[1]))
    pasa = g[1] - ref >= PASO and not g[3]
    print(f"\nElegida: **{g[0]}** ({g[1]:.1f} %, {g[2]} políticas). Pasa al examen: **{'sí' if pasa else 'no'}** "
          f"({g[1] - ref:+.1f} puntos sobre octava; hacen falta {PASO}).")
    solas(args.examen)


if __name__ == "__main__":
    main()
