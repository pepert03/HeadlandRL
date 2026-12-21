"""Part A of experiment 16: the ceiling of a perfect internal model.

  uv run python experiments/16_hybrid_model/analyse_ceiling.py [--root runs/modelo16] [--exam dev_set_v2]

Compares the eighth round with the eighth round imagining with the true vehicle and all its dynamics (`ceiling=1`),
scenario by scenario: feasible manoeuvres completed and collisions (exact McNemar), per condition. Applies the
criterion fixed in the README: "there is room" if the ceiling gains at least 1.5 points with p < 0.05 or collides in
fewer scenarios with p < 0.05.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

CONDS = ["base", "held_out", "held_out15", "held_out2", "both"]
NAME = {"base": "Medium perturbations", "held_out": "Unknown dynamics ×1", "held_out15": "×1.5",
          "held_out2": "×2", "both": "×1 and sensor noise"}
WIN, P_MAX = 1.5, 0.05  # criterion (README)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/modelo16")
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--ref", default="round8")
    ap.add_argument("--model", default="ceiling")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT / args.root
    print(f"Set: `{args.exam}`\n")
    print(f"| Condition | `{args.ref}` | Collisions | `{args.model}` | Collisions | Difference | Only `{args.model}` succeeds / "
          f"only `{args.ref}` (p) | Only `{args.model}` collides / only `{args.ref}` (p) | 4 or 5 segments | Room |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    margin = {}
    for c in CONDS:
        fa, fb = (root / m / c / f"exam_{args.exam}" for m in (args.model, args.ref))
        if not (fa / "episodes.csv").exists() or not (fb / "episodes.csv").exists():
            print(f"| {c} | unfinished | | | | | | | | |")
            continue
        a, b = A.measures(fa), A.measures(fb)
        s1, s2, p = A.mcnemar(a["ep"], b["ep"])
        x, y, pc, _, _ = A.collisions(a["ep"], b["ep"])
        diff = a["ok"] - b["ok"]
        ids = [i for i in a["ep"] if i in b["ep"] and A.is_feasible(a["ep"][i]) and int(float(a["ep"][i]["ref_segments"])) >= 4]
        long_rate = "–"
        if ids:
            long_rate = (f"{100 * sum(int(a['ep'][i]['success']) for i in ids) / len(ids):.1f} % against "
                     f"{100 * sum(int(b['ep'][i]['success']) for i in ids) / len(ids):.1f} %")
        margin[c] = (diff >= WIN and p < P_MAX) or (x < y and pc < P_MAX)
        print(f"| {c} ({NAME[c]}) | {b['ok']:.1f} % (n = {b['n']}) | {b['ch']:.1f} % | {a['ok']:.1f} % | {a['ch']:.1f} % | "
              f"{diff:+.1f} | {s1} / {s2} ({p:.2g}) | {x} / {y} ({pc:.2g}) | {long_rate} | {'yes' if margin[c] else 'no'} |")
    if len(margin) < len(CONDS):
        print("\nConditions missing: the criterion is not applied yet.")
        return
    print("\n## Criterion\n")
    if margin["held_out"] or margin["both"]:
        print("There is room with the usual unknown dynamics (`held_out` or `both`): the goal of parts B "
              "and C is to recover at least half of it in those conditions.")
    elif margin["held_out15"] or margin["held_out2"]:
        print("There is only room with stronger unknown dynamics (×1.5 or ×2): line 1 is measured as robustness to "
              "stronger dynamics.")
    else:
        print("There is no room in any condition: in this simulator the dynamics model is not the limiting factor.")


if __name__ == "__main__":
    main()
