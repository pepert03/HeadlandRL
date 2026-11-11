"""Compara dos politicas en el examen por nivel de dinamica no modelada (0 / 0,5 / 1).

Exito sobre escenarios factibles por semilla, Welch entre semillas. Desglosa los fallos por motivo (filas,
borde superior, lateral, tiempo agotado) y, en las maniobras completadas, la distancia minima a las filas
(mediana), el tiempo y los tramos.

  uv run python scripts/comparar_niveles.py E_pert_margen E_pert
  uv run python scripts/comparar_niveles.py F_pert_margen F_pert

Cada condicion se busca en runs/<cond>/seed_<s>/niveles/nivel_<L>/ y, si no esta,
en runs/comparar_estimadores/seed_<s>/<cond>/nivel_<L>/.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("0", "0.5", "1")
FALLOS = {"vine_row": "filas", "out_of_bounds_top": "borde sup.", "out_of_bounds_side": "lateral", "timeout": "tiempo"}


def exam(cond: str, s: int, L: str) -> list[dict] | None:
    for p in (ROOT / f"runs/{cond}/seed_{s}/niveles/nivel_{L}", ROOT / f"runs/comparar_estimadores/seed_{s}/{cond}/nivel_{L}"):
        f = p / "exam_eval_set_v1/episodes.csv"
        if f.exists():
            with open(f, newline="") as fh:
                return [r for r in csv.DictReader(fh) if r["feasible"] == "1"]
    return None


def seed_stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["success"] == "1"]
    motivo = ["timeout" if r["timeout"] == "1" else r["reason"] for r in rows if r["success"] != "1"]
    med = lambda k: float(np.median([float(r[k]) for r in ok])) if ok else np.nan  # noqa: E731
    return {"exito": len(ok) / len(rows),
            **{k: motivo.count(k) / len(rows) for k in FALLOS},
            "dist_filas_cm": 100 * med("min_row_dist"), "tiempo_s": med("time_s"), "tramos": med("segments")}


def main() -> None:
    a, b = sys.argv[1:3]
    for L in LEVELS:
        A = [seed_stats(r) for s in range(10) if (r := exam(a, s, L))]
        B = [seed_stats(r) for s in range(10) if (r := exam(b, s, L))]
        if not A or not B:
            print(f"nivel {L}: faltan resultados ({a}: {len(A)}, {b}: {len(B)})")
            continue
        print(f"\n## nivel {L}: {a} (n={len(A)}) frente a {b} (n={len(B)})")
        for k in ["exito", *FALLOS, "dist_filas_cm", "tiempo_s", "tramos"]:
            x, y = np.array([d[k] for d in A]), np.array([d[k] for d in B])
            p = stats.ttest_ind(x, y, equal_var=False).pvalue
            pct = k == "exito" or k in FALLOS
            f = (lambda v: f"{100 * v:5.1f} %") if pct else (lambda v: f"{v:6.2f}")
            nombre = FALLOS.get(k, k) if k in FALLOS else k
            print(f"{('fallo ' + nombre) if k in FALLOS else nombre:>16}: {f(x.mean())} ± {f(x.std(ddof=1)).strip()}"
                  f"  vs  {f(y.mean())} ± {f(y.std(ddof=1)).strip()}   p={p:.3g}")


if __name__ == "__main__":
    main()
