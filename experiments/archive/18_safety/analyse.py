"""Experiment 18: applies the README rules to the variants with the learned basis only in the actuators.

  uv run python experiments/archive/18_safety/analyse.py                              # development set
  uv run python experiments/archive/18_safety/analyse.py --confirm hiba             # exam eval_set_v3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common_exam import collisions, success, merge, read, upper_limit, pairs, binomial_p  # noqa: E402

ROOTS = ("runs/modelo18", "runs/modelo16", "runs/reserva15", "runs/reserva17")
CONDS = ["base", "held_out", "held_out15", "held_out2", "both"]
STRONG, NORMAL = ["held_out15", "held_out2"], ["base", "held_out", "both"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", help="chosen variant: compared on the exam")
    ap.add_argument("--exam", default="eval_set_v3")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ex = args.exam if args.confirm else "dev_set_v2"
    variants = [args.confirm] if args.confirm else ["hiba", "hibt", "hibc"]
    O = {c: read("round8", c, ex, ROOTS) for c in CONDS}
    if any(v is None for v in O.values()):
        print("results of the eighth round missing:", [c for c, v in O.items() if v is None])
        return
    n = len(O["base"])
    print(f"`{ex}`: {n} scenarios, {sum(int(r['feasible']) for r in O['base'].values())} feasible.\n")
    print("| Condition | `round8` | " + " | ".join(f"`{v}`" for v in variants) + " |")
    print("|---|---|" + "---|" * len(variants))
    V = {v: {c: read(v, c, ex, ROOTS) for c in CONDS} for v in variants}
    for c in CONDS:
        row = f"| `{c}` | {success(O[c]):.1f} % ({collisions(O[c]):.1f} %) |"
        for v in variants:
            d = V[v][c]
            if d is None:
                row += " – |"
                continue
            x, y = pairs(d, O[c], "success", feasible_only=True)
            cx, cy = pairs(d, O[c], "collided")
            row += (f" {success(d) - success(O[c]):+.1f} (p = {binomial_p(x, y):.2g}); collisions {collisions(d):.1f} %, "
                     f"{cx} / {cy} (p = {binomial_p(cx, cy):.2g}) |")
        print(row)
    print("\nIn each cell: difference in manoeuvres completed against the eighth round; scenarios with a collision, and only "
          "the variant collides / only the eighth.\n")
    validas = []
    for v in variants:
        if any(V[v][c] is None for c in CONDS):
            print(f"- `{v}`: conditions missing.")
            continue
        cx, cy = pairs(merge(*[V[v][c] for c in STRONG]), merge(*[O[c] for c in STRONG]), "collided")
        safety = cx < cy and binomial_p(cx, cy) < 0.05
        worst = min(success(V[v][c]) - success(O[c]) for c in CONDS)
        if args.confirm:
            lim = {c: upper_limit(V[v][c], O[c]) for c in NORMAL}
            normal = all(x < 1.0 for x in lim.values())
            txt = "95 % bound of the extra collisions: " + ", ".join(f"`{c}` {x:+.2f}" for c, x in lim.items())
        else:
            worse_conds = [c for c in NORMAL if (lambda p: p[0] > p[1] and binomial_p(*p) < 0.05)(pairs(V[v][c], O[c], "collided"))]
            normal = not worse_conds
            txt = "does not collide more in the normal case" if normal else f"collides more in {worse_conds}"
        ok = safety and worst >= -1.0 and normal
        print(f"- `{v}`: with ×1.5 and ×2 together, only the variant collides / only the eighth {cx} / {cy} "
              f"(p = {binomial_p(cx, cy):.2g}) → {'recovers' if safety else 'does not recover'} safety; worst difference "
              f"in manoeuvres {worst:+.1f}; {txt}. **{'Met' if ok else 'Not met'}.**")
        if ok:
            validas.append((cy - cx, v))
    if not args.confirm:
        validas = [(q, v) for q, v in validas if v != "hibc"]  # hibc is the reference from experiment 16
        if validas:
            validas.sort(key=lambda t: (-t[0], t[1] != "hiba"))
            print(f"\n**Proceeds to the exam: `{validas[0][1]}`.**")
        else:
            print("\n**No variant meets it: negative result, the exam is not touched.**")


if __name__ == "__main__":
    main()
