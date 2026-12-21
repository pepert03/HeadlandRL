"""Compares two policies on the exam at each level of unmodelled dynamics (0 / 0.5 / 1).

Success on feasible scenarios per seed, Welch test across seeds. Breaks failures down by cause (rows,
top boundary, side boundary, timeout) and, for completed manoeuvres, reports the minimum distance to the rows
(median), the time and the number of segments.

  uv run python scripts/compare_levels.py E_pert_margin E_pert
  uv run python scripts/compare_levels.py F_pert_margin F_pert

Each condition is looked up in runs/<cond>/seed_<s>/levels/level_<L>/ and, if not there,
in runs/compare_estimators/seed_<s>/<cond>/level_<L>/.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("0", "0.5", "1")
FAILURE_LABELS = {"vine_row": "rows", "out_of_bounds_top": "top edge", "out_of_bounds_side": "side", "timeout": "timeout"}


def exam(cond: str, s: int, L: str) -> list[dict] | None:
    for p in (ROOT / f"runs/{cond}/seed_{s}/levels/level_{L}", ROOT / f"runs/compare_estimators/seed_{s}/{cond}/level_{L}"):
        f = p / "exam_eval_set_v1/episodes.csv"
        if f.exists():
            with open(f, newline="") as fh:
                return [r for r in csv.DictReader(fh) if r["feasible"] == "1"]
    return None


def seed_stats(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["success"] == "1"]
    reason = ["timeout" if r["timeout"] == "1" else r["reason"] for r in rows if r["success"] != "1"]
    med = lambda k: float(np.median([float(r[k]) for r in ok])) if ok else np.nan  # noqa: E731
    return {"success": len(ok) / len(rows),
            **{k: reason.count(k) / len(rows) for k in FAILURE_LABELS},
            "row_dist_cm": 100 * med("min_row_dist"), "time_s": med("time_s"), "segments": med("segments")}


def main() -> None:
    a, b = sys.argv[1:3]
    for L in LEVELS:
        A = [seed_stats(r) for s in range(10) if (r := exam(a, s, L))]
        B = [seed_stats(r) for s in range(10) if (r := exam(b, s, L))]
        if not A or not B:
            print(f"level {L}: missing results ({a}: {len(A)}, {b}: {len(B)})")
            continue
        print(f"\n## level {L}: {a} (n={len(A)}) vs {b} (n={len(B)})")
        for k in ["success", *FAILURE_LABELS, "row_dist_cm", "time_s", "segments"]:
            x, y = np.array([d[k] for d in A]), np.array([d[k] for d in B])
            p = stats.ttest_ind(x, y, equal_var=False).pvalue
            pct = k == "success" or k in FAILURE_LABELS
            f = (lambda v: f"{100 * v:5.1f} %") if pct else (lambda v: f"{v:6.2f}")
            name = FAILURE_LABELS.get(k, k) if k in FAILURE_LABELS else k
            print(f"{('failure ' + name) if k in FAILURE_LABELS else name:>16}: {f(x.mean())} ± {f(x.std(ddof=1)).strip()}"
                  f"  vs  {f(y.mean())} ± {f(y.std(ddof=1)).strip()}   p={p:.3g}")


if __name__ == "__main__":
    main()
