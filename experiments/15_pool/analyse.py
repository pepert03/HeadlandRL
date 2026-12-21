"""Experiment 15: new policies in the planner's pool.

  uv run python experiments/15_pool/analyse.py                                  # development set
  uv run python experiments/15_pool/analyse.py --exam eval_set_v2 --winner nov_lote
  uv run python experiments/15_pool/analyse.py --replicate                        # new exam (eval_set_v3)

With the development set (default): per variant and condition, feasible manoeuvres completed, collisions,
the scenario-by-scenario comparison with `round8` (exact McNemar) and the ms per decision; then the measure
(mean of `base` and `both`) and the selection rule fixed in the README. With --exam eval_set_v2 and --winner,
the confirmation criterion against the already examined eighth round (runs/robustness/round8). With --replicate, the
replication criterion on the new exam (eval_set_v3) for `nov_peq` and `nov_lote`: "completes more" (McNemar with
p < 0.025), "does not collide more" (95 % upper bound of the collision difference below 1 point) and "collides more".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/11_robustness"))

from analyse import read, mcnemar, rate  # noqa: E402

VARIANTS = ["nov_lote", "nov_gan", "nov_ambas", "nov_peq"]
CRITERION = ["base", "both"]
SECONDARY = ["level0", "level1", "sensors", "held_out"]
TIE, STEP, COLLISIONS, MS_MAX = 0.5, 1.5, 0.5, 500.0  # selection (README)
WIN, LOSE, P_MAX = 1.5, 1.0, 0.05  # confirmation (README)
REPLICATE = ["nov_peq", "nov_lote"]  # replication candidates, the preferred one first (fewer policies)
P_REPLICATE, COLLISION_MARGIN, P_COLLIDES = 0.025, 1.0, 0.05  # replication (README)
is_feasible = lambda r: int(r["feasible"]) == 1  # noqa: E731


def collisions(a: dict, b: dict) -> tuple[int, int, float, float, float]:
    """Collisions of a against b, scenario by scenario over all common scenarios: (only a collides, only
    b collides, exact two-sided p, difference in points, one-sided 95 % upper bound of the difference)."""
    ids = [i for i in a if i in b]
    x = sum(int(a[i]["collided"]) and not int(b[i]["collided"]) for i in ids)
    y = sum(int(b[i]["collided"]) and not int(a[i]["collided"]) for i in ids)
    n, m = len(ids), x + y
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1.0
    diff = (x - y) / n
    et = math.sqrt(max(m - (x - y) ** 2 / n, 0.0)) / n
    return x, y, p, 100 * diff, 100 * (diff + 1.645 * et)


def folder(root: Path, name: str, cond: str, exam: str) -> Path | None:
    """Exam folder; the eighth round on the real exam is in runs/robustness."""
    for base in (root, ROOT / "runs/robustness"):
        d = base / name / cond / f"exam_{exam}"
        if (d / "episodes.csv").exists():
            return d
    return None


def n_policies(d: Path) -> int:
    """Policies in the pool, counted from the model specification (like `pool` in experiment 10)."""
    if not (d / "summary.json").exists():
        return 0  # without the summary it is unknown (0 is shown)
    spec = json.loads((d / "summary.json").read_text())["meta"]["model"]
    kw = dict(p.split("=", 1) for p in spec.split(":")[2:])
    parts = kw.get("pool", "own").split("+")
    n = 1 + (9 if parts[0] == "all" else 0) + 10 * len(parts[1:])
    return n + (len(kw["extra"].split("+")) if kw.get("extra") else 0)


def measures(d: Path) -> dict:
    eps = read(d / "episodes.csv")
    ok, n = rate(eps.values(), "success", is_feasible)
    ch, _ = rate(eps.values(), "collided")
    ms = [float(r["ms_plan"]) for r in eps.values() if r.get("ms_plan") not in (None, "")]
    return {"ep": eps, "ok": 100 * ok, "n": n, "ch": 100 * ch, "ms": sum(ms) / max(len(ms), 1), "pol": n_policies(d)}


def by_segments(a: dict, b: dict) -> str:
    """Success of a and b by segments of the reference manoeuvre (1, 2, 3, 4-5)."""
    out = []
    for name, tr in (("1", (1,)), ("2", (2,)), ("3", (3,)), ("4 or 5", (4, 5))):
        ids = [i for i in a if i in b and is_feasible(a[i]) and int(float(a[i]["ref_segments"])) in tr]
        if ids:
            fa = 100 * sum(int(a[i]["success"]) for i in ids) / len(ids)
            fb = 100 * sum(int(b[i]["success"]) for i in ids) / len(ids)
            out.append(f"{name} segments (n = {len(ids)}): {fa:.1f} % against {fb:.1f} %")
    return "; ".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/reserva15")
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--winner", default=None, help="with the real exam: the chosen variant")
    ap.add_argument("--replicate", action="store_true", help="replication criterion (by default, on eval_set_v3)")
    args = ap.parse_args()
    if args.replicate and args.exam == "dev_set_v2":
        args.exam = "eval_set_v3"
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT / args.root
    confirm = args.winner is not None
    variants = REPLICATE if args.replicate else [args.winner] if confirm else VARIANTS
    conds = CRITERION + (SECONDARY if confirm or args.replicate else [])
    data: dict = {}
    for name in ["round8"] + variants:
        for c in conds:
            d = folder(root, name, c, args.exam)
            if d is not None:
                data[name, c] = measures(d)
    if not data:
        print(f"no results for {args.exam} in {root}")
        return
    print(f"Set: `{args.exam}`\n")
    print("| Variant | Policies | Condition | Completed | Collisions | Against `round8` | "
          "Only the variant succeeds / only the eighth (p) | ms per decision |")
    print("|---|---|---|---|---|---|---|---|")
    for name in ["round8"] + variants:
        for c in conds:
            m = data.get((name, c))
            if m is None:
                continue
            ref = data.get(("round8", c))
            cmp, mc = "–", "–"
            if name != "round8" and ref is not None:
                only_v, only_o, p = mcnemar(m["ep"], ref["ep"])
                cmp, mc = f"{m['ok'] - ref['ok']:+.1f}", f"{only_v} / {only_o} ({p:.2g})"
            print(f"| {name} | {m['pol']} | {c} | {m['ok']:.1f} % (n = {m['n']}) | {m['ch']:.1f} % | {cmp} | {mc} | "
                  f"{m['ms']:.0f} |")

    def completes(name: str) -> bool:
        return all((name, c) in data for c in CRITERION)

    if not completes("round8"):
        print("\n`round8` is missing in `base` or `both`: no rule is applied.")
        return
    if args.replicate:
        print("\n## Collisions, scenario by scenario (all scenarios)\n")
        print("| Variant | Condition | Only the variant collides / only the eighth (p) | Difference | 95 % upper bound |")
        print("|---|---|---|---|---|")
        ch = {}
        for g in REPLICATE:
            for c in conds:
                if (g, c) in data and ("round8", c) in data:
                    ch[g, c] = collisions(data[g, c]["ep"], data["round8", c]["ep"])
                    x, y, p, diff, sup = ch[g, c]
                    print(f"| {g} | {c} | {x} / {y} ({p:.2g}) | {diff:+.2f} points | {sup:+.2f} points |")
        print("\n## Replication criterion\n")
        meet = []
        for g in REPLICATE:
            if not completes(g):
                print(f"- {g}: unfinished.")
                continue
            diff = {c: data[g, c]["ok"] - data["round8", c]["ok"] for c in CRITERION}
            pv = {c: mcnemar(data[g, c]["ep"], data["round8", c]["ep"])[2] for c in CRITERION}
            completes_more = any(diff[c] >= WIN and pv[c] < P_REPLICATE and diff[o] >= -LOSE for c, o in (CRITERION, CRITERION[::-1]))
            no_collision = all(ch[g, c][4] < COLLISION_MARGIN for c in CRITERION)
            collides = any(ch[g, c][0] > ch[g, c][1] and ch[g, c][2] < P_COLLIDES for c in CRITERION)
            if completes_more and no_collision:
                meet.append(g)
            print(f"- {g}: `base` {diff['base']:+.1f} (p = {pv['base']:.2g}), `both` {diff['both']:+.1f} "
                  f"(p = {pv['both']:.2g}). Completes more: **{'yes' if completes_more else 'no'}**. Does not collide more: "
                  f"**{'yes' if no_collision else 'no'}** (bounds {ch[g, 'base'][4]:+.2f} and {ch[g, 'both'][4]:+.2f}; "
                  f"margin {COLLISION_MARGIN}). Collides more: **{'yes' if collides else 'no'}**. By segments in `base` ({g} against "
                  f"round8): {by_segments(data[g, 'base']['ep'], data['round8', 'base']['ep'])}.")
        print(f"\nAdopted: **{meet[0] if meet else 'none'}**.")
        return
    if confirm:
        g = args.winner
        if not completes(g):
            print(f"\n`{g}` is missing in `base` or `both`.")
            return
        print("\n## Confirmation criterion\n")
        diff, pv, more_coll = {}, {}, {}
        for c in CRITERION:
            m, ref = data[g, c], data["round8", c]
            diff[c] = m["ok"] - ref["ok"]
            pv[c] = mcnemar(m["ep"], ref["ep"])[2]
            more_coll[c] = m["ch"] - ref["ch"]
            print(f"- `{c}`: {diff[c]:+.1f} points (p = {pv[c]:.3g}); collisions {more_coll[c]:+.1f} points. "
                  f"By segments ({g} against round8): {by_segments(m['ep'], ref['ep'])}.")
        wins = any(diff[c] >= WIN and pv[c] < P_MAX and diff[o] >= -LOSE for c, o in (CRITERION, CRITERION[::-1]))
        is_clean = all(more_coll[c] <= COLLISIONS for c in CRITERION)
        print(f"\nImproves the planner: **{'yes' if wins and is_clean else 'no'}**"
              + ("" if is_clean or not wins else " (it gains, but collides more than allowed)") + ".")
        return
    print("\n## Selection (mean of `base` and `both`)\n")
    ref = sum(data["round8", c]["ok"] for c in CRITERION) / 2
    print(f"- round8: {ref:.1f} %")
    cand = []
    for name in VARIANTS:
        if not completes(name):
            print(f"- {name}: unfinished.")
            continue
        mean_ok = sum(data[name, c]["ok"] for c in CRITERION) / 2
        more_coll = max(data[name, c]["ch"] - data["round8", c]["ch"] for c in CRITERION)
        ms = max(data[name, c]["ms"] for c in CRITERION)
        cand.append((name, mean_ok, data[name, "base"]["pol"], more_coll, ms))
        print(f"- {name}: {mean_ok:.1f} % ({mean_ok - ref:+.1f}); collisions at most {more_coll:+.1f} points; "
              f"{ms:.0f} ms per decision.")
    if len(cand) < len(VARIANTS):
        print("\nVariants missing: no choice yet.")
        return
    best = max(c[1] for c in cand)
    g = min((c for c in cand if best - c[1] < TIE), key=lambda c: (c[2], -c[1]))
    passes = g[1] - ref >= STEP and g[3] <= COLLISIONS and g[4] < MS_MAX
    print(f"\nWinner: **{g[0]}** ({g[1]:.1f} %, {g[2]} policies). Proceeds to the exam: **{'yes' if passes else 'no'}** "
          f"({g[1] - ref:+.1f} points over round8; {STEP} required).")
    small = next(c for c in cand if c[0] == "nov_peq")
    suffice = ref - small[1] <= STEP and small[3] <= COLLISIONS
    print(f"Are 21 policies enough? **{'yes' if suffice else 'no'}** (`nov_peq` is {small[1] - ref:+.1f} points from round8).")


if __name__ == "__main__":
    main()
