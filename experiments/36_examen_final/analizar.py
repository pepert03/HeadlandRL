"""Experimento 36: tablas del examen final (eval_set_v12) y veredicto de cada afirmacion fijada en el README.

  python experiments/36_examen_final/analizar.py [--examen eval_set_v12] [--raiz runs/final36]

Escribe en la carpeta del experimento `tabla.csv` (una fila por sistema y condicion, con intervalos de Wilson al
95 %) y `resultado.md` (las tablas y los veredictos). Los criterios son los de siempre (README).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
V = ("1", "True", "true", "1.0")
SISTEMAS = ["clasico", "fpert", "octava", "cp10_v4a", "ss10_r", "sr_ss10"]
CONDS = ["base", "sensores", "reservada", "ambas", "mj1", "mj2", "mj1s", "mjr", "mjb", "mjl", "mjlr"]
NOMBRE_COND = {"base": "propio", "sensores": "propio + ruido", "reservada": "propio + actuadores",
               "ambas": "propio + ruido + actuadores", "mj1": "MuJoCo campo", "mj2": "MuJoCo campo difícil",
               "mj1s": "MuJoCo campo + ruido", "mjr": "MuJoCo actuadores (nueva)", "mjb": "MuJoCo barro (nueva)",
               "mjl": "MuJoCo ladera (nueva)", "mjlr": "MuJoCo ladera + actuadores (nueva)"}
# bloques de las afirmaciones: nombre -> condiciones que se suman
BLOQUES = {"propio sin ruido": ["base", "reservada"], "propio con ruido": ["sensores", "ambas"],
           "campo sin ruido": ["mj1", "mj2"], "campo con ruido": ["mj1s"],
           "actuadores": ["mjr"], "barro": ["mjb"], "ladera": ["mjl"], "ladera + actuadores": ["mjlr"]}
NUEVAS = ["actuadores", "barro", "ladera", "ladera + actuadores"]
# afirmaciones (README): (clave, A, B, [(bloque, lo que se predijo)])
AFIRMACIONES = [
    ("A1", "ss10_r", "octava", [("campo sin ruido", "supera"), ("campo con ruido", "sustituye")]),
    ("A2", "ss10_r", "octava", [(b, "supera") for b in NUEVAS]),
    ("A3", "ss10_r", "octava", [("propio sin ruido", "no sustituye"), ("propio con ruido", "no sustituye")]),
    ("A4", "ss10_r", "cp10_v4a", [("campo sin ruido", "sustituye"), ("campo con ruido", "sustituye")]),
    ("A5", "octava", "clasico", [(b, "supera") for b in BLOQUES]),
    ("A6", "ss10_r", "clasico", [(b, "supera") for b in BLOQUES]),
]


def ok(r):
    return r["success"] in V and r["collided"] not in V


def ch(r):
    return r["collided"] in V


def leer(raiz: Path, ex: str, n: str, c: str):
    p = raiz / n / c / f"exam_{ex}" / "episodes.csv"
    if not p.exists():
        return None
    with open(p, newline="") as f:
        return {(c, int(r["id"])): r for r in csv.DictReader(f)}


def bloque(raiz, ex, n, conds):
    out = {}
    for c in conds:
        A = leer(raiz, ex, n, c)
        if A is None:
            return None
        out.update(A)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def cifras(A, pos):
    kp = [k for k in A if k[1] in pos]
    ki = [k for k in A if k[1] not in pos]
    return {"n_pos": len(kp), "completa": sum(ok(A[k]) for k in kp), "n": len(A), "choca": sum(ch(A[k]) for k in A),
            "n_imp": len(ki), "choca_imp": sum(ch(A[k]) for k in ki)}


def mc(A, B, ks, f):
    a = sum(f(A[k]) and not f(B[k]) for k in ks)
    b = sum(f(B[k]) and not f(A[k]) for k in ks)
    return a, b, (binomtest(a, a + b).pvalue if a + b else 1.0)


def comparar(A, B, pos):
    kp = [k for k in A if k[1] in pos]
    a, b, p = mc(A, B, kp, ok)
    ca, cb, pc = mc(A, B, list(A), ch)
    fa, fb = cifras(A, pos), cifras(B, pos)
    ea, eb = 100 * fa["completa"] / fa["n_pos"], 100 * fb["completa"] / fb["n_pos"]
    cha, chb = 100 * fa["choca"] / fa["n"], 100 * fb["choca"] / fb["n"]
    dif = ea - eb
    menos, mas = dif < 0 and p < 0.05, cha > chb and pc < 0.05
    if dif >= 1.5 and p < 0.05 and not mas:
        ver = "supera"
    elif menos:
        ver = "no llega"
    elif not menos and dif >= -2.0 and not mas:
        ver = "sustituye"
    else:
        ver = "no sustituye"
    return ver, (f"{ea:.1f} frente a {eb:.1f} ({dif:+.1f}; {a}/{b}, p = {p:.2g}); choques {cha:.1f} frente a "
                 f"{chb:.1f} ({ca}/{cb}, p = {pc:.2g})")


def cumple(ver: str, pred: str) -> bool:
    """'supera' cumple 'sustituye'; 'no sustituye' se cumple con 'no sustituye' o 'no llega'."""
    if pred == "supera":
        return ver == "supera"
    if pred == "sustituye":
        return ver in ("supera", "sustituye")
    return ver in ("no sustituye", "no llega")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examen", default="eval_set_v12")
    ap.add_argument("--raiz", default="runs/final36")
    args = ap.parse_args()
    raiz, ex = RAIZ / args.raiz, args.examen
    esc = json.loads((RAIZ / f"data/eval/{ex}.json").read_text(encoding="utf-8"))["scenarios"]
    pos = {int(s["id"]) for s in esc if s["feasible"]}
    md = [f"# Examen final: {ex} ({len(esc)} escenarios, {len(pos)} posibles)\n"]

    filas = []
    md.append("## Maniobras posibles completadas (%; entre paréntesis, % de escenarios con choque · % de imposibles con choque)\n")
    md.append("| Condición | " + " | ".join(f"`{s}`" for s in SISTEMAS) + " |")
    md.append("|---|" + "---|" * len(SISTEMAS))
    for c in CONDS:
        celdas = []
        for s in SISTEMAS:
            A = leer(raiz, ex, s, c)
            if A is None:
                celdas.append("—")
                continue
            f = cifras(A, pos)
            lo, hi = wilson(f["completa"], f["n_pos"])
            clo, chi = wilson(f["choca"], f["n"])
            filas.append({"sistema": s, "condicion": c, "posibles": f["n_pos"], "completa": f["completa"],
                          "completa_pct": 100 * f["completa"] / f["n_pos"], "completa_ic95": f"{lo:.1f}-{hi:.1f}",
                          "escenarios": f["n"], "choca": f["choca"], "choca_pct": 100 * f["choca"] / f["n"],
                          "choca_ic95": f"{clo:.1f}-{chi:.1f}", "imposibles": f["n_imp"], "choca_imp": f["choca_imp"],
                          "choca_imp_pct": 100 * f["choca_imp"] / max(f["n_imp"], 1)})
            celdas.append(f"{100 * f['completa'] / f['n_pos']:.1f} ({100 * f['choca'] / f['n']:.1f} · "
                          f"{100 * f['choca_imp'] / max(f['n_imp'], 1):.1f})")
        md.append(f"| {NOMBRE_COND[c]} (`{c}`) | " + " | ".join(celdas) + " |")
    with open(AQUI / "tabla.csv", "w", newline="", encoding="utf-8") as h:
        if filas:
            w = csv.DictWriter(h, fieldnames=list(filas[0]))
            w.writeheader()
            w.writerows(filas)

    md.append("\n## Afirmaciones fijadas antes de lanzar\n")
    for clave, a, b, preds in AFIRMACIONES:
        res = []
        for bl, pred in preds:
            A, B = bloque(raiz, ex, a, BLOQUES[bl]), bloque(raiz, ex, b, BLOQUES[bl])
            if A is None or B is None:
                res.append((bl, pred, None, "falta"))
                continue
            ver, t = comparar(A, B, pos)
            res.append((bl, pred, ver, t))
        n_ok = sum(v is not None and cumple(v, pr) for _, pr, v, _ in res)
        md.append(f"- **{clave}: `{a}` frente a `{b}` → se cumple lo predicho en {n_ok} de {len(res)} bloques**")
        md += [f"  - {bl} (se predijo \"{pr}\"): **{v or 'falta'}**{'' if v is not None and cumple(v, pr) else ' (NO se cumple)'} — {t}"
               for bl, pr, v, t in res]

    md.append("\n## La regla de parar: `ss10_r` frente a `sr_ss10` (descriptivo)\n")
    for bl, conds in BLOQUES.items():
        A, B = bloque(raiz, ex, "ss10_r", conds), bloque(raiz, ex, "sr_ss10", conds)
        if A is None or B is None:
            continue
        ki = [k for k in A if k[1] not in pos]
        kp = [k for k in A if k[1] in pos]
        ia, ib, pi = mc(A, B, ki, ch)
        a, b, p = mc(A, B, kp, ok)
        ea = 100 * np.mean([ok(A[k]) for k in kp])
        eb = 100 * np.mean([ok(B[k]) for k in kp])
        md.append(f"- {bl}: completa {ea:.1f} frente a {eb:.1f} ({a}/{b}, p = {p:.2g}); choca en imposibles "
                  f"{100 * np.mean([ch(A[k]) for k in ki]):.1f} frente a {100 * np.mean([ch(B[k]) for k in ki]):.1f} "
                  f"({ia}/{ib}, p = {pi:.2g})")
    (AQUI / "resultado.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
