"""Part D of experiment 16: the planner with the declared localisation error.

  uv run python experiments/16_hybrid_model/analyse_gps.py [--exam dev_set_v2] [--variants pos ret pos_ret]

Per variant and condition (`gps`, `gps_both`, `gps2` and `sensors`): feasible manoeuvres completed and scenarios
with a collision against the eighth round, scenario by scenario. Then the criterion fixed in the README with `gps` and
`gps_both` together: "collides less" (exact McNemar on the collisions, p < 0.05) and "does not lose manoeuvres" (at
most 1 point less), and "does not spoil" in `sensors` (error declared but absent; only for the variants with `pos`).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

CONDS = ["gps", "gps_both", "gps2", "sensors"]
NAME = {"gps": "GPS errors", "gps_both": "GPS errors and unknown dynamics", "gps2": "GPS errors ×2",
          "sensors": "No GPS errors (declared)"}
LOSE, P_MAX, COLLISION_MARGIN = 1.0, 0.05, 1.0  # criterion (README)


def binomial_p(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/modelo16")
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--variants", nargs="+", default=["ret", "pos", "pos_ret"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT / args.root
    exam_dir = lambda m, c: root / m / c / f"exam_{args.exam}"  # noqa: E731
    ref = {c: A.measures(exam_dir("round8", c)) for c in CONDS if (exam_dir("round8", c) / "episodes.csv").exists()}
    print(f"Set: `{args.exam}`\n")
    print("| Variant | Condition | `round8` | Collisions | Variant | Collisions | Difference | Only the variant succeeds / "
          "only the eighth (p) | Only the variant collides / only the eighth (p) | ms per decision |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    results = {}
    for v in args.variants:
        for c in CONDS:
            if c not in ref or not (exam_dir(v, c) / "episodes.csv").exists():
                continue
            a, b = A.measures(exam_dir(v, c)), ref[c]
            s1, s2, p = A.mcnemar(a["ep"], b["ep"])
            x, y, pc, _coll_diff, sup = A.collisions(a["ep"], b["ep"])
            results[v, c] = {"diff": a["ok"] - b["ok"], "s": (s1, s2), "ch": (x, y), "pc": pc, "sup": sup, "n": a["n"],
                         "ok": a["ok"], "cha": a["ch"]}
            print(f"| {v} | {c} ({NAME[c]}) | {b['ok']:.1f} % (n = {b['n']}) | {b['ch']:.1f} % | {a['ok']:.1f} % | "
                  f"{a['ch']:.1f} % | {a['ok'] - b['ok']:+.1f} | {s1} / {s2} ({p:.2g}) | {x} / {y} ({pc:.2g}) | "
                  f"{a['ms']:.0f} |")
    print("\n## Criterion (`gps` and `gps_both` together)\n")
    meet = []
    for v in args.variants:
        if (v, "gps") not in results or (v, "gps_both") not in results:
            print(f"- {v}: unfinished.")
            continue
        x = sum(results[v, c]["ch"][0] for c in ("gps", "gps_both"))
        y = sum(results[v, c]["ch"][1] for c in ("gps", "gps_both"))
        s1 = sum(results[v, c]["s"][0] for c in ("gps", "gps_both"))
        s2 = sum(results[v, c]["s"][1] for c in ("gps", "gps_both"))
        n = sum(results[v, c]["n"] for c in ("gps", "gps_both"))
        diff = 100.0 * (s1 - s2) / n
        fewer = x < y and binomial_p(x, y) < P_MAX
        no_loss = diff >= -LOSE
        txt = (f"- {v}: collisions, only the variant {x} / only the eighth {y} (p = {binomial_p(x, y):.2g}); manoeuvres {diff:+.1f} "
               f"points ({s1} / {s2}). Collides less: **{'yes' if fewer else 'no'}**. Does not lose manoeuvres: "
               f"**{'yes' if no_loss else 'no'}**.")
        worsens = False
        if "pos" in v:
            r = results.get(("pos", "sensors")) or results.get((v, "sensors"))
            if r is None:
                txt += " `sensors` is missing."
                worsens = True
            else:
                # with the development set, "does not collide more" means no more collisions with p < 0.05; with
                # the exam, that the 95 % upper bound is below 1 point
                collides_more = (r["ch"][0] > r["ch"][1] and r["pc"] < P_MAX) if args.exam.startswith("dev") else r["sup"] >= COLLISION_MARGIN
                worsens = r["diff"] < -LOSE or collides_more
                txt += (f" In `sensors`: {r['diff']:+.1f} points, collisions {r['ch'][0]} / {r['ch'][1]} (bound "
                        f"{r['sup']:+.2f}). Does not spoil: **{'no' if worsens else 'yes'}**.")
        print(txt)
        if fewer and no_loss and not worsens:
            meet.append((x - y, len(v), v))
    print(f"\nMeets it: **{min(meet)[2] if meet else 'none'}**" + (f" (of {[c[2] for c in sorted(meet)]})"
                                                                         if len(meet) > 1 else "") + ".")


if __name__ == "__main__":
    main()
