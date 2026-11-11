"""Resumen compacto de los examenes, para leerlo con una conexion corta al CESGA.

Busca runs/<cond>/seed_*/[geometria_mapa/]exam_eval_set_v1/episodes.csv y escribe una tabla
(exito sobre factibles, choques, regimenes, brusquedad del volante, tramos y tiempo; media +-
desviacion entre semillas). Anade la AUC de las alarmas del experimento 02 si las hay.

  uv run --no-sync python scripts/resumen.py E_pert F_pert E_pert_largo ... > runs/resumen.md
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGS = ["id", "ood_geometry", "ood_dynamics", "ood_joint", "feasibility_edge", "nominal"]


def seed_stats(p: Path) -> dict:
    rows = [r for r in csv.DictReader(open(p)) if r["feasible"] == "1"]
    ok = [r for r in rows if r["success"] == "1"]

    def m(k, rs):
        return float(np.mean([float(r[k]) for r in rs])) if rs else float("nan")

    d = {"exito": 100 * len(ok) / len(rows), "choques": 100 * np.mean([r["collided"] == "1" for r in rows]),
         "volante": m("smooth_delta_deg", ok), "tramos": m("segments", ok), "tiempo": m("time_s", ok)}
    for g in REGS:
        rr = [r for r in rows if r["regime"] == g]
        d[g] = 100 * np.mean([r["success"] == "1" for r in rr]) if rr else float("nan")
    return d


def fmt(v: list[float], nd: int = 0) -> str:
    v = np.array(v, float)
    return f"{np.nanmean(v):.{nd}f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.{nd}f}"


def main() -> None:
    conds = sys.argv[1:]
    print("| Condición | n | Éxito | Choques | " + " | ".join(REGS) + " | Volante | Tramos | Tiempo |")
    print("|---" * (8 + len(REGS)) + "|")
    for c in conds:
        files = []
        for s in range(10):
            d = ROOT / "runs" / c / f"seed_{s}"
            for sub in ("geometria_mapa/", ""):
                p = d / f"{sub}exam_eval_set_v1" / "episodes.csv"
                if p.exists():
                    files.append(p)
                    break
        if not files:
            print(f"| {c} | 0 |" + " |" * (7 + len(REGS)))
            continue
        S = [seed_stats(p) for p in files]
        col = lambda k, nd=0: fmt([x[k] for x in S], nd)  # noqa: E731
        print(f"| {c} | {len(S)} | {col('exito')} | {col('choques')} | "
              + " | ".join(col(g) for g in REGS)
              + f" | {col('volante', 2)} | {col('tramos', 2)} | {col('tiempo', 1)} |")
    # alarmas del experimento 02 (una tabla auc.md por semilla y monitor)
    res = ROOT / "experiments/02_monitor_seguridad/resultados"
    mons = sorted({p.parent.name for p in res.glob("seed_*/*/auc.md")})
    if mons:
        print("\n| Alarma | n | " + " | ".join(["Choque", "Perturbación", "Imposible"]) + " |\n|---|---|---|---|---|")
        for mo in mons:
            vals = []
            for p in sorted(res.glob(f"seed_*/{mo}/auc.md")):
                lines = p.read_text(encoding="utf-8").splitlines()[2:]
                vals.append([float(x.strip("| ").split("|")[-1]) for x in lines])
            n = min(len(v) for v in vals)
            a = np.array([v[:n] for v in vals])
            print(f"| {mo} | {len(a)} | " + " | ".join(fmt(a[:, i], 3) for i in range(n)) + " |")


if __name__ == "__main__":
    main()
