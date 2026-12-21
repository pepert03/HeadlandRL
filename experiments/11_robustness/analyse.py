"""Table of the robustness exam (experiment 11).

  uv run python experiments/11_robustness/analyse.py [--root runs/robustness] [--exam eval_set_v2]

Per model and condition: feasible manoeuvres completed (as always, with 5 segments or fewer and continuing down the
alley), collisions and time-outs over all scenarios, and the scenario-by-scenario comparison with the
`base` condition of the same model (exact McNemar). With held-out dynamics, left versus right turns.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

CONDS = ["base", "sensors", "held_out", "both", "level0", "level1", "sensors2", "held_out05"]  # last 4: secondary
NAMES = {"best": "Best model (exp. 10)", "distilled": "Distilled network (exp. 12)", "fpert": "F_pert",
           "classical": "Classical (mean vehicle)"}


def read(path: Path) -> dict[int, dict]:
    with open(path, newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def mcnemar(a: dict, b: dict, col: str = "success") -> tuple[int, int, float]:
    """(only a succeeds, only b succeeds, exact two-sided p) on the common feasible scenarios."""
    ids = [i for i in a if i in b and int(a[i]["feasible"])]
    n01 = sum(int(a[i][col]) and not int(b[i][col]) for i in ids)
    n10 = sum(int(b[i][col]) and not int(a[i][col]) for i in ids)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)
    return n01, n10, p


def rate(rows, col, cond=lambda r: True) -> tuple[float, int]:
    subset = [r for r in rows if cond(r)]
    return (sum(int(float(r[col])) for r in subset) / len(subset) if subset else float("nan")), len(subset)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/robustness")
    ap.add_argument("--exam", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = Path(args.root)
    for m in [d.name for d in sorted(root.iterdir()) if d.is_dir()]:
        data = {c: read(root / m / c / f"exam_{args.exam}" / "episodes.csv") for c in CONDS
                 if (root / m / c / f"exam_{args.exam}" / "episodes.csv").exists()}
        if not data:
            continue
        print(f"\n## {NAMES.get(m, m)}\n")
        print("| Condition | Completed | …with ≤ 5 segments | …and continues down the alley | Collisions | Time-out | "
              "Versus base: loses / gains (p) |")
        print("|---|---|---|---|---|---|---|")
        for c, d in data.items():
            rows = list(d.values())
            is_feasible = lambda r: int(r["feasible"]) == 1  # noqa: E731
            ok, n = rate(rows, "success", is_feasible)
            ok5 = sum(int(r["success"]) and int(r["segments"]) <= 5 for r in rows if is_feasible(r)) / n
            row_rate = rate(rows, "success_row", is_feasible)[0] if "success_row" in rows[0] else float("nan")
            cho, tmo = rate(rows, "collided")[0], rate(rows, "timeout")[0]
            comparison = "–"
            if c != "base" and "base" in data:
                n01, n10, p = mcnemar(data["base"], d)
                comparison = f"{n01} / {n10} (p = {p:.3g})"
            print(f"| {c} | {ok:.1%} (n = {n}) | {ok5:.1%} | {row_rate:.1%} | {cho:.1%} | {tmo:.1%} | {comparison} |")
        for c in ("held_out", "both"):
            if c in data and "mirror" in next(iter(data[c].values())):
                rows = [r for r in data[c].values() if int(r["feasible"])]
                left, n_left = rate(rows, "success", lambda r: int(r["mirror"]) == 1)
                right, n_right = rate(rows, "success", lambda r: int(r["mirror"]) == 0)
                print(f"\n{c}: left turns {left:.1%} (n = {n_left}), right turns {right:.1%} (n = {n_right}).")
                if "base" in data:
                    b = [r for r in data["base"].values() if int(r["feasible"])]
                    iz0 = rate(b, "success", lambda r: int(r["mirror"]) == 1)[0]
                    de0 = rate(b, "success", lambda r: int(r["mirror"]) == 0)[0]
                    print(f"  (in base, the same scenarios: {iz0:.1%} and {de0:.1%})")
        if "ms_plan" in next(iter(next(iter(data.values())).values())):
            for c, d in data.items():
                ms = [float(r["ms_plan"]) for r in d.values()]
                print(f"  {c}: {sum(ms) / len(ms):.0f} ms per decision")


if __name__ == "__main__":
    main()
