"""Experiment 19, part B: applies the README rules to `lar_lote` with the feasibility model.

  uv run python experiments/19_feasibility/analyse.py                                 # development sets
  uv run python experiments/19_feasibility/analyse.py --confirm pos_qv              # exam eval_set_v5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_exam import collisions, success, read, upper_limit, pairs, binomial_p  # noqa: E402

ROOTS = ("runs/posible19", "runs/reserva17", "runs/reserva15", "runs/modelo16")
VARIANTS = ["pos_q", "pos_qv", "pos_v", "pos_v4", "pos_v3", "pos_qv3"]  # the last three, second batch
BATCH2 = VARIANTS[3:]
EDGE, DEV = "dev_edge_v1", "dev_set_v2"


def col_mean(d: dict, field: str, n_feasible: bool) -> float:
    v = [float(r[field]) for r in d.values() if bool(int(r["feasible"])) == n_feasible and r.get(field, "") != ""]
    return sum(v) / max(len(v), 1)


def confirm(v: str, ex: str) -> None:
    print(f"`{ex}`: `{v}` against the eighth round.\n")
    print("| Condition | `round8` | Variant | Difference | Only the variant succeeds / only the eighth (p) | Collisions | "
          "Only the variant collides / only the eighth | 95 % bound |")
    print("|---|---|---|---|---|---|---|---|")
    results = {}
    for c in ("base", "both", "level0", "level1", "sensors", "held_out"):
        a, o = read(v, c, ex, ROOTS), read("round8", c, ex, ROOTS)
        if a is None or o is None:
            continue
        x, y = pairs(a, o, "success", feasible_only=True)
        cx, cy = pairs(a, o, "collided")
        results[c] = (success(a) - success(o), binomial_p(x, y), upper_limit(a, o))
        print(f"| `{c}` | {success(o):.1f} % | {success(a):.1f} % | {results[c][0]:+.1f} | {x} / {y} ({binomial_p(x, y):.2g}) | "
              f"{collisions(o):.1f} → {collisions(a):.1f} % | {cx} / {cy} | {results[c][2]:+.2f} |")
    if {"base", "both"} <= set(results):
        b, a = results["base"], results["both"]
        completes_more = ((b[0] >= 1.5 and b[1] < 0.05 and a[0] >= -1.0) or (a[0] >= 1.5 and a[1] < 0.05 and b[0] >= -1.0))
        safe = b[2] < 1.0 and a[2] < 1.0
        print(f"\n- **Completes more:** {'yes' if completes_more else 'no'}. **Does not collide more:** {'yes' if safe else 'no'} "
              f"(bounds {b[2]:+.2f} and {a[2]:+.2f}; margin 1).")
        print(f"- **Verdict: {'becomes the best model (ninth round)' if completes_more and safe else 'not adopted'}.**")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm")
    ap.add_argument("--exam", default="eval_set_v5")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.confirm:
        confirm(args.confirm, args.exam)
        return
    oct_b, lar_b = read("round8", "both", EDGE, ROOTS), read("lar_lote", "both", EDGE, ROOTS)
    lar_dev = sum(success(read("lar_lote", c, DEV, ROOTS)) for c in ("base", "both")) / 2
    imp = lambda d: sum(int(r["collided"]) for r in d.values() if not int(r["feasible"]))  # noqa: E731
    print("| Model | Infeasible with a collision (`both`) | Against `lar_lote` (p) | Against the eighth round (p) | "
          "Feasible completed in `dev_edge_v1` (`both` / `base`) | `dev_set_v2` (mean) | Mean probability: "
          "feasible / infeasible | Decisions with veto |")
    print("|---|---|---|---|---|---|---|---|")
    print(f"| `round8` | {imp(oct_b)} | | | {success(oct_b):.1f} / {success(read('round8', 'base', EDGE, ROOTS)):.1f} % | "
          f"{sum(success(read('round8', c, DEV, ROOTS)) for c in ('base', 'both')) / 2:.1f} % | | |")
    print(f"| `lar_lote` | {imp(lar_b)} | | | {success(lar_b):.1f} / {success(read('lar_lote', 'base', EDGE, ROOTS)):.1f} % | "
          f"{lar_dev:.1f} % | | |")
    validas = []
    for v in VARIANTS:
        B = {c: read(v, c, EDGE, ROOTS) for c in ("base", "both")}
        D = {c: read(v, c, DEV, ROOTS) for c in ("base", "both")}
        if any(d is None for d in list(B.values()) + list(D.values())):
            print(f"| `{v}` | results missing | | | | | | |")
            continue
        xl, yl = pairs(B["both"], lar_b, "collided", infeasible_only=True)
        xo, yo = pairs(B["both"], oct_b, "collided", infeasible_only=True)
        dev = (success(D["base"]) + success(D["both"])) / 2
        removes = xl < yl and binomial_p(xl, yl) < 0.05 and not (xo > yo and binomial_p(xo, yo) < 0.05)
        cheap_ = dev >= lar_dev - 1.0
        print(f"| `{v}` | {imp(B['both'])} | {xl} / {yl} ({binomial_p(xl, yl):.2g}) | {xo} / {yo} ({binomial_p(xo, yo):.2g}) | "
              f"{success(B['both']):.1f} / {success(B['base']):.1f} % | {dev:.1f} % | "
              f"{col_mean(B['both'], 'p_feasible', True):.2f} / {col_mean(B['both'], 'p_feasible', False):.2f} | "
              f"{100 * col_mean(B['both'], 'frac_veto', True):.0f} % / {100 * col_mean(B['both'], 'frac_veto', False):.0f} % |")
        if removes and cheap_:
            validas.append((dev, v))
    print("\nAgainst another model: infeasible scenarios where only the variant collides / only the other.\n")
    if validas:
        best = max(d for d, _ in validas)
        chosen = next(v for v in VARIANTS if any(w == v and d >= best - 0.5 for d, w in validas))
        print(f"**Valid: {', '.join(f'`{v}`' for _, v in validas)}. Chosen: `{chosen}`. Proceeds to the exam `eval_set_v5`.**")
    else:
        print("**No variant is valid: negative result, no exam is touched.**")


if __name__ == "__main__":
    main()
