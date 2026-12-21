"""Part C1 of experiment 14: persistent localisation errors (bias, jumps and delay).

  uv run python experiments/14_foundations/analyse_gps.py [--root runs/robustness] [--exam eval_set_v2]

Compares, scenario by scenario (exact McNemar), each GPS condition with its reference without it: `gps` and `gps2`
against `sensors` (same sensor noise), and `gps_both` against `both` (plus unknown dynamics).
Criterion (README, fixed before examining), for the best model (`round8`): the result holds if it loses
less than 5 points in `gps` and in `gps_both` and collides in less than 2 % of the scenarios.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_robustness"))

from analyse import read, mcnemar, rate  # noqa: E402

PAIRS = [("gps", "sensors"), ("gps2", "sensors"), ("gps_both", "both")]
MODELS = {"round8": "Best model (eighth round)", "fpert": "F_pert (single policy)", "classical": "Classical (mean vehicle)",
           "no_policies": "Planner without policies"}
MAX_LOSS, MAX_COLLISIONS = 5.0, 2.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/robustness")
    ap.add_argument("--exam", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT / args.root
    verdict = {}
    for m, name in MODELS.items():
        data = {}
        for c in {x for par in PAIRS for x in par}:
            f = root / m / c / f"exam_{args.exam}" / "episodes.csv"
            if f.exists():
                data[c] = read(f)
        if not any(g in data for g, _ in PAIRS):
            continue
        print(f"\n## {name}\n")
        print("| Condition | Completed | Collisions | Reference | Completed (ref.) | Collisions (ref.) | Difference | "
              "Lost / gained (p) |")
        print("|---|---|---|---|---|---|---|---|")
        for g, r in PAIRS:
            if g not in data or r not in data:
                continue
            a, b = data[r], data[g]
            feasible = lambda x: int(x["feasible"]) == 1  # noqa: E731
            ok_r, _ = rate(a.values(), "success", feasible)
            ok_g, _ = rate(b.values(), "success", feasible)
            ch_r, _ = rate(a.values(), "collided")
            ch_g, _ = rate(b.values(), "collided")
            loses, wins, p = mcnemar(a, b)
            print(f"| {g} | {100 * ok_g:.1f} % | {100 * ch_g:.1f} % | {r} | {100 * ok_r:.1f} % | {100 * ch_r:.1f} % | "
                  f"{100 * (ok_g - ok_r):+.1f} | {loses} / {wins} ({p:.2g}) |")
            if m == "round8" and g != "gps2":
                verdict[g] = (100 * (ok_r - ok_g), 100 * ch_g)
    if verdict:
        print("\n## Criterion (best model)\n")
        everything = True
        for g, (loses, collisions) in verdict.items():
            ok = loses < MAX_LOSS and collisions < MAX_COLLISIONS
            everything &= ok
            print(f"- `{g}`: loses {loses:.1f} points (limit {MAX_LOSS:g}) and collides in {collisions:.1f} % "
                  f"(limit {MAX_COLLISIONS:g} %): **{'met' if ok else 'not met'}**.")
        print(f"\nThe result **{'holds' if everything and len(verdict) == 2 else 'does not hold'}** with persistent "
              "localisation errors.")


if __name__ == "__main__":
    main()
