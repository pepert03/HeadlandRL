"""Compact summary of the exams, to read over a short connection to CESGA.

Looks for runs/<cond>/seed_*/[geometry_map/]exam_eval_set_v1/episodes.csv and writes a table
(success on feasible, collisions, regimes, steering roughness, segments and time; mean +-
standard deviation across seeds). Adds the AUC of the experiment 02 alarms if present.

  uv run --no-sync python scripts/exam_summary.py E_pert F_pert E_pert_extended ... > runs/summary.md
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

    d = {"success": 100 * len(ok) / len(rows), "collisions": 100 * np.mean([r["collided"] == "1" for r in rows]),
         "steering": m("smooth_delta_deg", ok), "segments": m("segments", ok), "timeout": m("time_s", ok)}
    for g in REGS:
        rr = [r for r in rows if r["regime"] == g]
        d[g] = 100 * np.mean([r["success"] == "1" for r in rr]) if rr else float("nan")
    return d


def fmt(v: list[float], nd: int = 0) -> str:
    v = np.array(v, float)
    return f"{np.nanmean(v):.{nd}f} ± {np.nanstd(v, ddof=1) if len(v) > 1 else 0:.{nd}f}"


def main() -> None:
    conds = sys.argv[1:]
    print("| Condition | n | Success | Collisions | " + " | ".join(REGS) + " | Steering | Segments | Time |")
    print("|---" * (8 + len(REGS)) + "|")
    for c in conds:
        files = []
        for s in range(10):
            d = ROOT / "runs" / c / f"seed_{s}"
            for subdir in ("geometry_map/", ""):
                p = d / f"{subdir}exam_eval_set_v1" / "episodes.csv"
                if p.exists():
                    files.append(p)
                    break
        if not files:
            print(f"| {c} | 0 |" + " |" * (7 + len(REGS)))
            continue
        S = [seed_stats(p) for p in files]
        col = lambda k, nd=0: fmt([x[k] for x in S], nd)  # noqa: E731
        print(f"| {c} | {len(S)} | {col('success')} | {col('collisions')} | "
              + " | ".join(col(g) for g in REGS)
              + f" | {col('steering', 2)} | {col('segments', 2)} | {col('timeout', 1)} |")
    # experiment 02 alarms (one auc.md table per seed and monitor)
    results_dir = ROOT / "experiments/02_safety_monitor/results"
    mons = sorted({p.parent.name for p in results_dir.glob("seed_*/*/auc.md")})
    if mons:
        print("\n| Alarm | n | " + " | ".join(["Collision", "Disturbance", "Infeasible"]) + " |\n|---|---|---|---|---|")
        for mo in mons:
            vals = []
            for p in sorted(results_dir.glob(f"seed_*/{mo}/auc.md")):
                lines = p.read_text(encoding="utf-8").splitlines()[2:]
                vals.append([float(x.strip("| ").split("|")[-1]) for x in lines])
            n = min(len(v) for v in vals)
            a = np.array([v[:n] for v in vals])
            print(f"| {mo} | {len(a)} | " + " | ".join(fmt(a[:, i], 3) for i in range(n)) + " |")


if __name__ == "__main__":
    main()
