"""Results table for all conditions and seeds (mean ± standard deviation).

Reads runs/<condition>/seed_<n>/[<variant>/]exam_<set>/summary.json. The
variant distinguishes exams of the same model: geometry_map / geometry_blind
(step F) and mu_center_dyn / mu_center_all (value of information for E).
Main metric: success on the feasible scenarios of each regime.

Usage:
  uv run python scripts/aggregate_results.py            # prints and writes runs/results.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REGIMES = [("id", "In-distribution"), ("ood_geometry", "OOD geometry"),
           ("ood_dynamics", "OOD dynamics"), ("ood_joint", "OOD joint"),
           ("feasibility_edge", "Feasibility edge"), ("nominal", "Nominal + noise")]
ORDER = ["A", "A2", "B", "C", "D", "D_hist", "E", "E · mu_center_dyn", "E · mu_center_all",
         "F · geometry_map", "F · geometry_blind", "F_jepa · geometry_map", "F_jepa · geometry_blind"]


def collect(root: Path, eval_set: str) -> dict:
    results: dict = defaultdict(lambda: defaultdict(dict))  # variant -> seed -> regimes
    for f in root.glob(f"*/seed_*/**/exam_{eval_set}/summary.json"):
        rel = f.relative_to(root).parts
        cond, seed = rel[0], int(re.sub(r"\D", "", rel[1]))
        subdirs = rel[2:-2]
        name = cond + (" · " + "/".join(subdirs) if subdirs else "")
        results[name][seed] = json.loads(f.read_text())["regimes"]
    return results


def stat(vals: list[float]) -> str:
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return "-"
    if len(v) == 1:
        return f"{100 * v[0]:.0f}"
    return f"{100 * v.mean():.0f} ± {100 * v.std(ddof=1):.0f}"


def table(results: dict, key: str, title: str) -> str:
    names = [n for n in ORDER if n in results] + sorted(n for n in results if n not in ORDER)
    head = "| Condition | seeds | " + " | ".join(r[1] for r in REGIMES) + " |"
    lines = [f"**{title}** (%, mean ± standard deviation across seeds)", "", head,
             "|---|---|" + "---|" * len(REGIMES)]
    for n in names:
        seeds = results[n]
        cells = [stat([seeds[s].get(r, {}).get(key) for s in seeds]) for r, _ in REGIMES]
        lines.append(f"| {n} | {len(seeds)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--eval-set", default="eval_set_v1")
    ap.add_argument("--out", default="runs/results.md")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    results = collect(Path(args.runs), args.eval_set)
    md = "\n\n".join([
        table(results, "success_rate_feasible", "Success on feasible scenarios"),
        table(results, "collision_rate", "Collisions (over all scenarios)"),
    ])
    print(md)
    Path(args.out).write_text(md + "\n", encoding="utf-8")
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
