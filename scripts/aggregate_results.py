"""Tabla de resultados de todas las condiciones y semillas (media ± desviacion).

Lee runs/<condicion>/seed_<n>/[<variante>/]exam_<conjunto>/summary.json. La
variante distingue examenes de un mismo modelo: geometria_mapa / geometria_ciego
(paso F) y mu_center_dyn / mu_center_all (valor de la informacion para E).
Metrica principal: exito sobre los escenarios factibles de cada regimen.

Uso:
  uv run python scripts/aggregate_results.py            # imprime y escribe runs/resultados.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REGIMES = [("id", "Dentro de distr."), ("ood_geometry", "OOD geometria"),
           ("ood_dynamics", "OOD dinamica"), ("ood_joint", "OOD conjunta"),
           ("feasibility_edge", "Frontera"), ("nominal", "Nominal + ruido")]
ORDER = ["A", "A2", "B", "C", "D", "D_hist", "E", "E · mu_center_dyn", "E · mu_center_all",
         "F · geometria_mapa", "F · geometria_ciego", "F_jepa · geometria_mapa", "F_jepa · geometria_ciego"]


def collect(root: Path, eval_set: str) -> dict:
    res: dict = defaultdict(lambda: defaultdict(dict))  # variante -> semilla -> regimenes
    for f in root.glob(f"*/seed_*/**/exam_{eval_set}/summary.json"):
        rel = f.relative_to(root).parts
        cond, seed = rel[0], int(re.sub(r"\D", "", rel[1]))
        sub = rel[2:-2]
        name = cond + (" · " + "/".join(sub) if sub else "")
        res[name][seed] = json.loads(f.read_text())["regimes"]
    return res


def stat(vals: list[float]) -> str:
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return "-"
    if len(v) == 1:
        return f"{100 * v[0]:.0f}"
    return f"{100 * v.mean():.0f} ± {100 * v.std(ddof=1):.0f}"


def table(res: dict, key: str, title: str) -> str:
    names = [n for n in ORDER if n in res] + sorted(n for n in res if n not in ORDER)
    head = "| Condición | semillas | " + " | ".join(r[1] for r in REGIMES) + " |"
    lines = [f"**{title}** (%, media ± desviación entre semillas)", "", head,
             "|---|---|" + "---|" * len(REGIMES)]
    for n in names:
        seeds = res[n]
        cells = [stat([seeds[s].get(r, {}).get(key) for s in seeds]) for r, _ in REGIMES]
        lines.append(f"| {n} | {len(seeds)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--eval-set", default="eval_set_v1")
    ap.add_argument("--out", default="runs/resultados.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    res = collect(Path(args.runs), args.eval_set)
    md = "\n\n".join([
        table(res, "success_rate_feasible", "Éxito en escenarios factibles"),
        table(res, "collision_rate", "Colisiones (sobre todos los escenarios)"),
    ])
    print(md)
    Path(args.out).write_text(md + "\n", encoding="utf-8")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
