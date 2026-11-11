"""Analisis del relevo (experimento 09): hibrido frente a sus componentes, por nivel de dinamica no modelada.

Exito sobre escenarios factibles. El clasico es determinista (un valor): se compara con prueba t de una
muestra sobre las 10 semillas del hibrido; con la politica aprendida, Welch entre semillas.

  uv run python experiments/09_hibrido/analizar.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ("0", "0.5", "1")
CONDS = {  # nombre: (clasico, aprendida)
    "oraculo": ("clasico_real", "E_pert"),
    "desplegable": ("clasico_nominal", "F_pert"),
    "desplegable_alarma": ("clasico_nominal", "F_pert"),
    "oraculo_selector": ("clasico_real", "E_pert"),
    "desplegable_selector": ("clasico_nominal", "F_pert"),
}
RELEVO = {"oraculo_selector": "oraculo", "desplegable_selector": "desplegable"}  # criterio del selector


def rows(p: Path) -> list[dict]:
    with open(p / "exam_eval_set_v1" / "episodes.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["feasible"] == "1"]


def rate(rs: list[dict]) -> float:
    return float(np.mean([int(r["success"]) for r in rs]))


def seeds(fn) -> list:
    out = []
    for s in range(10):
        try:
            out.append(fn(s))
        except FileNotFoundError:
            pass
    return out


def residual(cond: str = "E_res") -> None:
    print(f"\n## {cond} (RL residual) frente al clasico real y E_pert")
    for L in LEVELS:
        h = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/{cond}/seed_{s}/niveles/nivel_{L}"))))
        if not len(h):
            continue
        c = rate(rows(ROOT / f"runs/clasico_real/nivel_{L}"))
        a = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/comparar_estimadores/seed_{s}/E_pert/nivel_{L}"))))
        print(f"{L:>5} | {h.mean():.1%}±{h.std(ddof=1):.1%} (n={len(h)}) | clasico {c:.1%} p={stats.ttest_1samp(h, c).pvalue:.3g}"
              f" | E_pert {a.mean():.1%} p={stats.ttest_ind(h, a, equal_var=False).pvalue:.3g}")


def main() -> None:
    for name, (cl, rl) in CONDS.items():
        print(f"\n## {name}  (clasico: {cl}, aprendida: {rl})")
        print("nivel | hibrido | clasico | aprendida | p vs clasico | p vs aprendida | disparadores (por episodio)")
        for L in LEVELS:
            h_rows = seeds(lambda s: rows(ROOT / f"runs/hibrido/{name}/seed_{s}/nivel_{L}"))
            if not h_rows:
                continue
            h = np.array([rate(r) for r in h_rows])
            c = rate(rows(ROOT / f"runs/{cl}/nivel_{L}"))
            a = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/comparar_estimadores/seed_{s}/{rl}/nivel_{L}"))))
            pc = stats.ttest_1samp(h, c).pvalue
            pa = stats.ttest_ind(h, a, equal_var=False).pvalue
            rel = ""
            if name in RELEVO:
                r0 = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/hibrido/{RELEVO[name]}/seed_{s}/nivel_{L}"))))
                rel = f" | relevo {r0.mean():.1%} p={stats.ttest_ind(h, r0, equal_var=False).pvalue:.3g}"
            trig = Counter(r.get("trigger") or "ninguno" for rs in h_rows for r in rs)
            n = sum(trig.values())
            tr = ", ".join(f"{k} {v / n:.0%}" for k, v in trig.most_common())
            print(f"{L:>5} | {h.mean():.1%}±{h.std(ddof=1):.1%} | {c:.1%} | {a.mean():.1%}±{a.std(ddof=1):.1%} "
                  f"| {pc:.3g} | {pa:.3g} | {tr}{rel} (n={len(h)})")
        # exito por disparador (nivel 0.5) para ver que relevos rescatan
        L = "0.5"
        h_rows = seeds(lambda s: rows(ROOT / f"runs/hibrido/{name}/seed_{s}/nivel_{L}"))
        by = {}
        for rs in h_rows:
            for r in rs:
                by.setdefault(r.get("trigger") or "ninguno", []).append(int(r["success"]))
        print(f"  exito por disparador (nivel {L}): "
              + ", ".join(f"{k} {np.mean(v):.0%} (n={len(v)})" for k, v in sorted(by.items())))
    residual()


if __name__ == "__main__":
    main()
