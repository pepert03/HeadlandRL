"""Experiment 19, part A: the ceiling of selective caution, without running anything.

  uv run python experiments/19_feasibility/ceiling.py [--model runs/posible19/feasibility.npz]

With the existing results of experiment 17 (`lar_lote` and `lar_lote` with an always-on quorum of 4, `lar_q4`),
it composes scenario by scenario what a planner that is cautious only where the manoeuvre looks impossible would do:
  - quorum: `lar_q4` in the flagged scenarios and `lar_lote` in the rest;
  - veto: not moving in the flagged ones (neither completes nor collides) and `lar_lote` in the rest.
"Flagged" means: truly infeasible (the oracle) or model probability below a threshold, computed with the
REAL vehicle. It is a ceiling: while driving the vehicle is not known and the filter takes a few seconds to estimate it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from feasibility import FeasibilityModel  # noqa: E402


def binomial_p(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def read(model: str, cond: str, exam: str) -> dict:
    f = ROOT / "runs/reserva17" / model / cond / f"exam_{exam}" / "episodes.csv"
    return {int(r["id"]): r for r in csv.DictReader(open(f, encoding="utf-8"))}


def probabilities(m: FeasibilityModel, exam: str) -> dict:
    out = {}
    for s in json.load(open(ROOT / f"data/eval/{exam}.json", encoding="utf-8"))["scenarios"]:
        v, c = s["params"]["vehicle"], s["params"]["crop"]
        out[int(s["id"])] = float(m.prob(c["headland_width"], c["row_spacing"], c["n_lanes"], v["L"],
                                         math.radians(v["delta_max_deg"]), c.get("end_angle_deg", 0.0)))
    return out


STOPPED = {"success": 0, "collided": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/posible19/feasibility.npz")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = FeasibilityModel.load(ROOT / args.model)
    marks = [("oracle", None)] + [(f"model, threshold {u}", u) for u in (0.2, 0.3, 0.5, 0.7)]
    for exam in ("dev_edge_v1", "dev_set_v2"):
        p = probabilities(m, exam)
        for cond in ("both", "base"):
            a, q = read("lar_lote", cond, exam), read("lar_q4", cond, exam)
            try:
                o = read("round8", cond, exam)
            except FileNotFoundError:
                o = None
            ids = sorted(a)
            feasible = [i for i in ids if int(a[i]["feasible"])]
            imp = [i for i in ids if not int(a[i]["feasible"])]
            ex = lambda d: 100 * sum(int(d[i]["success"]) for i in feasible) / len(feasible)  # noqa: E731
            ch = lambda d, s: sum(int(d[i]["collided"]) for i in s)  # noqa: E731
            print(f"\n**`{exam}`, `{cond}`** ({len(feasible)} feasible and {len(imp)} infeasible). `lar_lote`: {ex(a):.1f} % "
                  f"of the feasible ones, {ch(a, imp)} collisions in infeasible and {ch(a, ids)} in total"
                  + (f"; round8: {ex(o):.1f} %, {ch(o, imp)} and {ch(o, ids)}" if o else "") + ".\n")
            print("| Where it is cautious | Mode | Feasible completed | Collisions in infeasible | Collisions in total |"
                  + (" Infeasible: only this collides / only the eighth (p) |" if o else ""))
            print("|---|---|---|---|---|" + ("---|" if o else ""))
            for name, u in marks:
                marked = {i: (not int(a[i]["feasible"])) if u is None else p[i] < u for i in ids}
                for mode, other in (("quorum", q), ("veto", None)):
                    mix = {i: ((other[i] if other else STOPPED) if marked[i] else a[i]) for i in ids}
                    row = f"| {name} | {mode} | {ex(mix):.1f} % | {ch(mix, imp)} | {ch(mix, ids)} |"
                    if o:
                        x = sum(int(mix[i]["collided"]) and not int(o[i]["collided"]) for i in imp)
                        y = sum(int(o[i]["collided"]) and not int(mix[i]["collided"]) for i in imp)
                        row += f" {x} / {y} ({binomial_p(x, y):.2g}) |"
                    print(row)


if __name__ == "__main__":
    main()
