"""Rollout frente a F_pert (o E_pert) en el examen, por nivel de dinamica no modelada.

Exito sobre factibles, choques sobre todos los escenarios, reconocimiento de imposibles (no chocar) y
tiempo agotado; Welch entre semillas. Del rollout: cuanto conduce otra candidata, cuanto esta parado,
cambios de candidata y milisegundos por plan.

  uv run python experiments/10_rollout/analizar.py todos [--base F_pert] [--raiz runs/rollout]
  uv run python experiments/10_rollout/analizar.py enorme_hip --contra enorme   (frente a otra variante)
  -> lee <raiz>/<nombre>/seed_<s>/nivel_<L>/exam_eval_set_v1/episodes.csv
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]


def load(p: Path) -> list[dict] | None:
    f = p / "exam_eval_set_v1/episodes.csv"
    if not f.exists():
        return None
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh))


def resumen(rows: list[dict]) -> dict:
    feas = [r for r in rows if r["feasible"] == "1"]
    inf = [r for r in rows if r["feasible"] == "0"]
    out = {"exito": np.mean([r["success"] == "1" for r in feas]),
           "choques": np.mean([r["collided"] == "1" for r in rows]),
           "tiempo": np.mean([r["timeout"] == "1" for r in feas]),
           "imposibles": np.mean([r["collided"] == "0" for r in inf]) if inf else np.nan}
    for k in ("frac_otra", "frac_parado", "cambios", "ms_plan", "err_filtro", "err_alumno"):
        if k in rows[0]:
            out[k] = np.mean([float(r[k]) for r in rows])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("nombre")
    ap.add_argument("--base", default="F_pert")
    ap.add_argument("--raiz", default="runs/rollout")
    ap.add_argument("--contra", default=None, help="otra variante de rollout como referencia (en vez de --base)")
    a = ap.parse_args()
    ref = a.contra or a.base
    for L in ("0", "0.5", "1"):
        R, B = [], []
        for s in range(10):
            r = load(ROOT / a.raiz / a.nombre / f"seed_{s}" / f"nivel_{L}")
            b = load(ROOT / a.raiz / a.contra / f"seed_{s}" / f"nivel_{L}" if a.contra
                     else ROOT / f"runs/comparar_estimadores/seed_{s}/{a.base}/nivel_{L}")
            if r and b:
                R.append(resumen(r))
                B.append(resumen(b))
        if not R:
            continue
        print(f"\n## nivel {L}: {a.nombre} frente a {ref} ({len(R)} semillas)")
        for k in ("exito", "choques", "tiempo", "imposibles"):
            x, y = np.array([d[k] for d in R]), np.array([d[k] for d in B])
            p = stats.ttest_ind(x, y, equal_var=False).pvalue if len(R) > 1 else np.nan
            print(f"  {k:>10}: {100 * np.nanmean(y):5.1f} % -> {100 * np.nanmean(x):5.1f} %  (p = {p:.3g})")
        extra = [k for k in ("frac_otra", "frac_parado", "cambios", "ms_plan", "err_filtro", "err_alumno") if k in R[0]]
        print("  " + "; ".join(f"{k} {np.mean([d[k] for d in R]):.3g}" for k in extra))


if __name__ == "__main__":
    main()
