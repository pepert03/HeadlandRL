"""Experiment 20: the best model in another physics engine (MuJoCo). Applies questions Q1-Q3 of the README.

  uv run python experiments/20_other_physics/analyse.py [--exam eval_set_v3]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_exam import collisions, success, merge, read, pairs, binomial_p  # noqa: E402

ROOTS = ("runs/physics20", "runs/modelo16", "runs/reserva15")
MODELS = ["classical", "fpert", "oct_sin", "round8", "hiba"]
CONDS = ["mj0", "mj1", "mj2", "mj1s"]


def compare(a: dict, b: dict) -> str:
    x, y = pairs(a, b, "success", feasible_only=True)
    cx, cy = pairs(a, b, "collided")
    return (f"{success(a) - success(b):+.1f} points, {x} / {y} (p = {binomial_p(x, y):.2g}); collisions {cx} / {cy} "
            f"(p = {binomial_p(cx, cy):.2g})")


def contributes(a: dict, b: dict) -> bool:
    x, y = pairs(a, b, "success", feasible_only=True)
    cx, cy = pairs(a, b, "collided")
    return (success(a) - success(b) >= 1.5 and binomial_p(x, y) < 0.05) or (cx < cy and binomial_p(cx, cy) < 0.05)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", default="dev_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ex = args.exam
    R = {(m, c): read(m, c, ex, ("runs/physics20",)) for m in MODELS for c in CONDS}
    ref = read("round8", "base", ex, ROOTS)
    print(f"`{ex}`. Feasible manoeuvres completed and, in brackets, scenarios with a collision.\n")
    print("| Model | " + " | ".join(f"`{c}`" for c in CONDS) + " |")
    print("|---|" + "---|" * len(CONDS))
    for m in MODELS:
        print(f"| `{m}` | " + " | ".join("–" if R[m, c] is None else f"{success(R[m, c]):.1f} % ({collisions(R[m, c]):.1f} %)"
                                         for c in CONDS) + " |")
    if ref:
        print(f"\nReference in our simulator (`base`): the eighth round completes {success(ref):.1f} % and collides in "
              f"{collisions(ref):.1f} %.")
    o = {c: R["round8", c] for c in CONDS}
    if o["mj1"] is not None:
        print("\n**Q2 · Is planning still worthwhile?** (`mj1`)")
        for m in ("fpert", "classical"):
            if R[m, "mj1"] is not None:
                x, y = pairs(o["mj1"], R[m, "mj1"], "success", feasible_only=True)
                print(f"- against `{m}`: {compare(o['mj1'], R[m, 'mj1'])} → "
                      f"{'yes' if x > y and binomial_p(x, y) < 0.05 else 'no'}")
    print("\n**Q3 · Does what it learns without labels contribute?** (`mj1` and `mj2` together)")
    for name, a, b in (("the linear correction (`round8` against `oct_sin`)", "round8", "oct_sin"),
                         ("the learned basis (`hiba` against `round8`)", "hiba", "round8")):
        if any(R[m, c] is None for m in (a, b) for c in ("mj1", "mj2")):
            print(f"- {name}: results missing")
            continue
        A, B = merge(R[a, "mj1"], R[a, "mj2"]), merge(R[b, "mj1"], R[b, "mj2"])
        print(f"- {name}: {compare(A, B)} → **{'contributes' if contributes(A, B) else 'does not contribute'}**")
        for c in CONDS:
            if R[a, c] is not None and R[b, c] is not None:
                print(f"  - `{c}`: {compare(R[a, c], R[b, c])}")


if __name__ == "__main__":
    main()
