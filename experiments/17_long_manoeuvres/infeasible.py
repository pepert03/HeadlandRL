"""What happens in the infeasible scenarios and how many segments the successes use (experiment 17, descriptive).

  uv run python experiments/17_long_manoeuvres/infeasible.py [--models round8 lar_lote] [--exams dev_set_v2 eval_set_v4]

Runs nothing. Per model and condition: in the infeasible scenarios, how many end in a collision and after how many
segments; in the feasible ones, how many successes use more than 5 segments (the limit with which the exam defines
"feasible") and how many collisions happen after the fifth segment. Used to decide how to keep the planner from
attempting what cannot be done.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def read(model: str, cond: str, exam: str) -> dict | None:
    for root in ("runs/reserva17", "runs/reserva15", "runs/modelo16", "runs/robustness"):
        f = ROOT / root / model / cond / f"exam_{exam}" / "episodes.csv"
        if f.exists():
            return A.read(f)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["round8", "lar_lote"])
    ap.add_argument("--exams", nargs="+", default=["dev_set_v2", "eval_set_v4"])
    ap.add_argument("--conds", nargs="+", default=["base", "both"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")  # noqa: E731
    print("| Set | Condition | Model | Infeasible | Collide | Segments at collision | Seconds at collision (median) | "
          "Feasible: successes | With more than 5 segments | Collisions in feasible | Of which, with more than 5 segments |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for ex in args.exams:
        for c in args.conds:
            for m in args.models:
                d = read(m, c, ex)
                if d is None:
                    continue
                imp = [r for r in d.values() if not int(r["feasible"])]
                feasible = [r for r in d.values() if int(r["feasible"])]
                ch = [r for r in imp if int(r["collided"])]
                ok = [r for r in feasible if int(r["success"])]
                chp = [r for r in feasible if int(r["collided"])]
                tr = sorted(collections.Counter(int(f(r, "segments")) for r in ch).items())
                t = f"{np.median([f(r, 'time_s') for r in ch]):.0f}" if ch else "–"
                print(f"| {ex} | {c} | {m} | {len(imp)} | {len(ch)} | {tr} | {t} | {len(ok)} | "
                      f"{sum(f(r, 'segments') > 5 for r in ok)} | {len(chp)} | {sum(f(r, 'segments') > 5 for r in chp)} |")


if __name__ == "__main__":
    main()
