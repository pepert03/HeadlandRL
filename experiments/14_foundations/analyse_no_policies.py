"""Part B of experiment 14: the planner without learned policies (`no_policies`) against the best model (`round8`).

  uv run python experiments/14_foundations/analyse_no_policies.py [--root runs/robustness] [--exam eval_set_v2]

For each condition: feasible manoeuvres completed and collisions of each one, the scenario-by-scenario comparison
(exact McNemar) and the cost of deciding (ms per decision, seconds of Hybrid A* per episode, replans).
Criterion (README, fixed before examining), with `base` and `both`: within 3 points or less in both, the learned
policies are not needed for the result; 10 or more in either, the learned pool is justified.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_robustness"))

from analyse import read, mcnemar, rate  # noqa: E402

CONDS = ["base", "both", "level0", "level1", "sensors", "held_out", "gps", "gps_both"]
NEAR, FAR = 3.0, 10.0


def col_mean(rows, col) -> float:
    v = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
    return sum(v) / len(v) if v else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/robustness")
    ap.add_argument("--exam", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT / args.root
    print("| Condition | Without policies | Collisions | Eighth round | Collisions | Difference | Only eighth succeeds / only "
          "without policies (p) | ms per decision | Hybrid A* per episode (s) | Replans |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    gap = {}
    feasible = lambda x: int(x["feasible"]) == 1  # noqa: E731
    for c in CONDS:
        fa, fb = (root / m / c / f"exam_{args.exam}" / "episodes.csv" for m in ("no_policies", "round8"))
        if not fa.exists():
            continue
        a = read(fa)
        ok_a, n = rate(a.values(), "success", feasible)
        ch_a, _ = rate(a.values(), "collided")
        cost = f"{col_mean(a.values(), 'ms_plan'):.0f} | {col_mean(a.values(), 's_astar'):.0f} | {col_mean(a.values(), 'replans'):.1f}"
        if not fb.exists():
            print(f"| {c} | {100 * ok_a:.1f} % (n = {n}) | {100 * ch_a:.1f} % | – | – | – | – | {cost} |")
            continue
        b = read(fb)
        ok_b, _ = rate(b.values(), "success", feasible)
        ch_b, _ = rate(b.values(), "collided")
        only_b, only_a, p = mcnemar(b, a)  # (only the eighth succeeds, only no_policies succeeds)
        gap[c] = 100 * (ok_b - ok_a)
        print(f"| {c} | {100 * ok_a:.1f} % (n = {n}) | {100 * ch_a:.1f} % | {100 * ok_b:.1f} % | {100 * ch_b:.1f} % | "
              f"{-gap[c]:+.1f} | {only_b} / {only_a} ({p:.2g}) | {cost} |")
    if "base" in gap and "both" in gap:
        worst = max(gap["base"], gap["both"])
        if worst <= NEAR:
            v = "the learned policies **are not needed** for the result (within 3 points or less in both)"
        elif worst >= FAR:
            v = "the learned pool **is justified** (10 points or more behind in at least one)"
        else:
            v = "the policies **contribute, but less than it seemed** (between 3 and 10 points)"
        print(f"\nCriterion: without policies it is {gap['base']:.1f} points behind in `base` and {gap['both']:.1f} in `both`: {v}.")
    else:
        print("\n`base` or `both` is missing (from no_policies or the eighth round): the criterion is not applied yet.")


if __name__ == "__main__":
    main()
