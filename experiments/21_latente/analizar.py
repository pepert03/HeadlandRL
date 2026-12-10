"""Experimento 21: el modelo del mundo latente frente al planificador con modelo a mano, en MuJoCo (P1-P3 del README).

  uv run python experiments/21_latente/analizar.py [--examen eval_set_v3] [--curva]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comun_examen import ROOT, choques, exito, juntar, leer, pares, pbin  # noqa: E402

RAICES = ("runs/latente21", "runs/fisica20")
CONDS = ["mj0", "mj1", "mj2", "mj1s"]
SEMILLAS = (0, 1, 2)
NUEVOS = {"lat_plan": "lat_plan_s{}", "lat_pi": "lat_pi_s{}", "lat2_plan": "lat2_plan_s{}", "lat2_pi": "lat2_pi_s{}",
          "lat3_plan": "lat3_plan_s{}", "lat3_pi": "lat3_pi_s{}",
          "lat4_plan": "lat4_plan_s{}", "lat4_pi": "lat4_pi_s{}",
          "lat5f_plan": "lat5f_plan_s{}", "lat5f_pi": "lat5f_pi_s{}",
          "ppo_mj": "oraculos/E_pert_mj/seed_{}"}
VIEJOS = ["clasico", "fpert", "oct_sin", "octava"]


def campo(d: dict) -> dict | None:
    """`mj1` y `mj2` juntas."""
    return None if d.get("mj1") is None or d.get("mj2") is None else juntar(d["mj1"], d["mj2"])


def frente(a: dict, b: dict) -> str:
    x, y = pares(a, b, "success", solo_posibles=True)
    cx, cy = pares(a, b, "collided")
    return (f"{exito(a) - exito(b):+.1f} puntos, {x} / {y} (p = {pbin(x, y):.2g}); choques {choques(a):.1f} % frente a "
            f"{choques(b):.1f} %, {cx} / {cy} (p = {pbin(cx, cy):.2g})")


def veredicto_p1(a: dict, b: dict) -> str:
    x, y = pares(a, b, "success", solo_posibles=True)
    cx, cy = pares(a, b, "collided")
    dif, p = exito(a) - exito(b), pbin(x, y)
    choca_mas = cx > cy and pbin(cx, cy) < 0.05
    if dif >= 1.5 and p < 0.05 and not choca_mas:
        v = "supera"
    elif dif < 0 and p < 0.05:
        v = "no llega"
    else:
        v = "empata"
    if pbin(cx, cy) < 0.05:
        v += ", y choca más" if cx > cy else ", y choca menos"
    return v


def aporta(a: dict, b: dict) -> bool:
    x, y = pares(a, b, "success", solo_posibles=True)
    cx, cy = pares(a, b, "collided")
    return (exito(a) - exito(b) >= 1.5 and pbin(x, y) < 0.05) or (cx < cy and pbin(cx, cy) < 0.05)


def curva(raiz: str = "runs/latente21") -> None:
    print("\nCurva del conductor de evaluación (maniobras completadas desde la salida real, biblioteca de entrenamiento):\n")
    print("| Semilla | " + " | ".join(f"{h}–{h + 1} h" for h in range(6)) + " | Pasos | Actualizaciones |")
    print("|---|" + "---|" * 8)
    for s in SEMILLAS:
        f = ROOT / raiz / f"seed_{s}" / "progreso.csv"
        if not f.exists():
            continue
        filas = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["tipo"] == "eval"]
        todas = list(csv.DictReader(open(f, encoding="utf-8")))
        celdas = []
        for h in range(6):
            sub = [r for r in filas if h <= float(r["horas"]) < h + 1]
            n = sum(int(r["episodios"]) for r in sub)
            celdas.append("–" if n == 0 else f"{100 * sum(float(r['exito']) * int(r['episodios']) for r in sub) / n:.0f} % ({n})")
        print(f"| {s} | " + " | ".join(celdas) + f" | {int(todas[-1]['pasos']):,} | {int(todas[-1]['actualizaciones']):,} |"
              .replace(",", " "))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--curva", action="store_true")
    ap.add_argument("--tanda", type=int, default=1, choices=[1, 2, 3, 4, 5], help="con que tanda se responden P1-P3")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ex = args.examen
    R = {m: {c: leer(m, c, ex, RAICES) for c in CONDS} for m in VIEJOS}
    for m, patron in NUEVOS.items():
        for s in SEMILLAS:
            R[f"{m}_s{s}"] = {c: leer(patron.format(s), c, ex, RAICES) for c in CONDS}

    print(f"`{ex}`. Maniobras posibles completadas y, entre paréntesis, escenarios con choque.\n")
    print("| Modelo | " + " | ".join(f"`{c}`" for c in CONDS) + " | `mj1` y `mj2` |")
    print("|---|" + "---|" * (len(CONDS) + 1))

    def celda(d):
        return "–" if d is None else f"{exito(d):.1f} % ({choques(d):.1f} %)"

    mediana = {}
    for m in NUEVOS:
        hechas = [(exito(campo(R[f"{m}_s{s}"])), s) for s in SEMILLAS if campo(R[f"{m}_s{s}"]) is not None]
        if hechas:
            mediana[m] = sorted(hechas)[len(hechas) // 2][1] if len(hechas) % 2 else sorted(hechas)[0][1]
        for s in SEMILLAS:
            d = R[f"{m}_s{s}"]
            marca = " (mediana)" if mediana.get(m) == s and len(hechas) > 1 else ""
            print(f"| `{m}`, semilla {s}{marca} | " + " | ".join(celda(d[c]) for c in CONDS) + f" | {celda(campo(d))} |")
    # lat_pi se compara con la misma semilla que lat_plan
    LP, LPI = {1: ("lat_plan", "lat_pi"), 2: ("lat2_plan", "lat2_pi"), 3: ("lat3_plan", "lat3_pi"),
               4: ("lat4_plan", "lat4_pi"), 5: ("lat5f_plan", "lat5f_pi")}[args.tanda]
    if LP in mediana:
        mediana[LPI] = mediana[LP]
    for m in VIEJOS:
        print(f"| `{m}` | " + " | ".join(celda(R[m][c]) for c in CONDS) + f" | {celda(campo(R[m]))} |")

    if LP not in mediana:
        print(f"\nFaltan los exámenes de `{LP}`.")
    else:
        s = mediana[LP]
        A = campo(R[f"{LP}_s{s}"])
        ms = [float(r["ms_decision"]) for r in A.values() if r.get("ms_decision")]
        print(f"\nSemilla mediana de `{LP}`: {s}. Tiempo por decisión: {sum(ms) / max(len(ms), 1):.0f} ms.")
        print("\n**P1 · ¿Supera al planificador con el modelo a mano?** (`mj1` y `mj2` juntas)")
        for b in ("octava", "oct_sin"):
            B = campo(R[b])
            if B is not None:
                print(f"- frente a `{b}`: {frente(A, B)} → **{veredicto_p1(A, B)}**")
                for c in CONDS:
                    if R[f"{LP}_s{s}"][c] is not None and R[b][c] is not None:
                        print(f"  - `{c}`: {frente(R[f'{LP}_s{s}'][c], R[b][c])}")
        for nombre, b in (("P2 · ¿Aporta imaginar en el latente? (el modelo planificando frente a su política sola, misma semilla)", f"{LPI}_s{s}"),
                          ("P3 · ¿Aporta el modelo del mundo frente a aprender sin modelo? (el modelo planificando frente a `ppo_mj`)",
                           f"ppo_mj_s{mediana['ppo_mj']}" if "ppo_mj" in mediana else None)):
            B = campo(R[b]) if b else None
            print(f"\n**{nombre}**")
            print("- faltan resultados" if B is None else f"- {frente(A, B)} → **{'sí' if aporta(A, B) else 'no'}**")
        for nombre, m in (("`ppo_mj` (mediana) frente a `fpert`", "ppo_mj"),):
            if m in mediana and campo(R["fpert"]) is not None:
                print(f"\nDe paso, {nombre}: {frente(campo(R[f'{m}_s{mediana[m]}']), campo(R['fpert']))}")
                for b in ("octava", "oct_sin"):
                    print(f"- `ppo_mj` frente a `{b}`: {frente(campo(R[f'{m}_s{mediana[m]}']), campo(R[b]))}")
    if args.curva:
        curva()
        if (ROOT / "runs/latente21b").exists():
            print("\nSegunda tanda:")
            curva("runs/latente21b")
        if (ROOT / "runs/latente22").exists():
            print("\nExperimento 22 (tamaño completo, tarjeta gráfica):")
            curva("runs/latente22")
        if (ROOT / "runs/latente23").exists():
            print("\nExperimento 23 (saltos de hasta 6 calles):")
            curva("runs/latente23")
        if (ROOT / "runs/latente25").exists():
            print("\nExperimento 25 (entrenado con el vehículo estimado):")
            curva("runs/latente25")


if __name__ == "__main__":
    main()
