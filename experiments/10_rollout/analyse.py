"""Rollout against F_pert (or E_pert) on the exam, per level of unmodelled dynamics.

Success on feasible scenarios, collisions over all scenarios, recognition of infeasible ones (not colliding)
and time-outs; Welch across seeds. For the rollout: how long another candidate drives, how long it is
stopped, candidate switches and milliseconds per plan.

  uv run python experiments/10_rollout/analyse.py all [--base F_pert] [--root runs/rollout]
  uv run python experiments/10_rollout/analyse.py enorme_hip --against huge   (against another variant)
  -> reads <root>/<name>/seed_<s>/level_<L>/exam_eval_set_v1/episodes.csv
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


def summary(rows: list[dict]) -> dict:
    feas = [r for r in rows if r["feasible"] == "1"]
    inf = [r for r in rows if r["feasible"] == "0"]
    out = {"success": np.mean([r["success"] == "1" for r in feas]),
           "collisions": np.mean([r["collided"] == "1" for r in rows]),
           "timeout": np.mean([r["timeout"] == "1" for r in feas]),
           "infeasible": np.mean([r["collided"] == "0" for r in inf]) if inf else np.nan}
    for k in ("frac_other", "frac_stopped", "changes", "ms_plan", "filter_err", "err_student"):
        if k in rows[0]:
            out[k] = np.mean([float(r[k]) for r in rows])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--base", default="F_pert")
    ap.add_argument("--root", default="runs/rollout")
    ap.add_argument("--against", default=None, help="another rollout variant as the reference (instead of --base)")
    a = ap.parse_args()
    ref = a.against or a.base
    for L in ("0", "0.5", "1"):
        R, B = [], []
        for s in range(10):
            r = load(ROOT / a.root / a.name / f"seed_{s}" / f"level_{L}")
            b = load(ROOT / a.root / a.against / f"seed_{s}" / f"level_{L}" if a.against
                     else ROOT / f"runs/compare_estimators/seed_{s}/{a.base}/level_{L}")
            if r and b:
                R.append(summary(r))
                B.append(summary(b))
        if not R:
            continue
        print(f"\n## level {L}: {a.name} against {ref} ({len(R)} seeds)")
        for k in ("success", "collisions", "timeout", "infeasible"):
            x, y = np.array([d[k] for d in R]), np.array([d[k] for d in B])
            p = stats.ttest_ind(x, y, equal_var=False).pvalue if len(R) > 1 else np.nan
            print(f"  {k:>10}: {100 * np.nanmean(y):5.1f} % -> {100 * np.nanmean(x):5.1f} %  (p = {p:.3g})")
        extra = [k for k in ("frac_other", "frac_stopped", "changes", "ms_plan", "filter_err", "err_student") if k in R[0]]
        print("  " + "; ".join(f"{k} {np.mean([d[k] for d in R]):.3g}" for k in extra))


if __name__ == "__main__":
    main()
