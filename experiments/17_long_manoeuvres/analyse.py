"""Experiment 17: policies trained specifically for long manoeuvres, in the planner's pool.

  uv run python experiments/17_long_manoeuvres/analyse.py [--exam dev_set_v2]

With the development set: each pool with `E_pert_long` against the same pool without them and against the eighth
round (feasible manoeuvres completed, collisions, and the same only for 4- or 5-segment ones), the experiment's
question ("the long policies help"), the selection rule and proceeding to the exam, as fixed in the README. Also
the single policies (without the planner), if evaluated.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

PAIRS = {"lar_oct": "round8", "lar_lote": "nov_lote", "lar_peq": "nov_peq"}
CRITERION = ["base", "both"]
TIE, STEP, P_MAX = 0.5, 1.5, 0.05


def binomial_p(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def load(name: str, cond: str, exam: str) -> dict | None:
    for root in ("runs/reserva17", "runs/reserva15", "runs/modelo16", "runs/robustness"):
        d = ROOT / root / name / cond / f"exam_{exam}"
        if (d / "episodes.csv").exists():
            return A.measures(d)
    return None


def long_manoeuvres(a: dict, b: dict) -> tuple[int, int, int, float, float]:
    """In the 4- or 5-segment scenarios: (only a succeeds, only b succeeds, n, success of a, success of b)."""
    ids = [i for i in a if i in b and A.is_feasible(a[i]) and int(float(a[i]["ref_segments"])) >= 4]
    sa = sum(int(a[i]["success"]) and not int(b[i]["success"]) for i in ids)
    sb = sum(int(b[i]["success"]) and not int(a[i]["success"]) for i in ids)
    n = max(len(ids), 1)
    return sa, sb, len(ids), 100 * sum(int(a[i]["success"]) for i in ids) / n, 100 * sum(int(b[i]["success"]) for i in ids) / n


def standalone(exam: str) -> None:
    """The single policies in `base`: overall success and in 4- or 5-segment manoeuvres, mean over repetitions."""
    from scipy import stats

    results = {}
    for cond in ("E_pert_win_batch", "E_pert_long"):
        tot, long_ = [], []
        for k in range(10):
            f = ROOT / "runs/reserva17/oracles" / cond / f"seed_{k}" / "base" / f"exam_{exam}" / "episodes.csv"
            if not f.exists():
                continue
            rows = [r for r in csv.DictReader(open(f, newline="")) if int(r["feasible"])]
            tot.append(100 * np.mean([int(r["success"]) for r in rows]))
            long_.append(100 * np.mean([int(r["success"]) for r in rows if int(float(r["ref_segments"])) >= 4]))
        if tot:
            results[cond] = (np.array(tot), np.array(long_))
    if len(results) < 2:
        return
    print("\n## The single policies (without the planner), `base`\n")
    print("| Policies | Rep. | Completed | In 4- or 5-segment manoeuvres |")
    print("|---|---|---|---|")
    for cond, (t, l) in results.items():
        print(f"| `{cond}` | {len(t)} | {t.mean():.1f} ± {t.std(ddof=1):.1f} % | {l.mean():.1f} ± {l.std(ddof=1):.1f} % |")
    a, b = results["E_pert_long"], results["E_pert_win_batch"]
    print(f"\nDifference: overall {a[0].mean() - b[0].mean():+.1f} (p = {stats.ttest_ind(a[0], b[0], equal_var=False).pvalue:.3g}); "
          f"4 or 5 segments {a[1].mean() - b[1].mean():+.1f} (p = {stats.ttest_ind(a[1], b[1], equal_var=False).pvalue:.3g}).")


def confirm(v: str, exam: str) -> None:
    """Confirmation criterion (README): the chosen one against the eighth round on the new exam."""
    conds = CRITERION + ["level0", "level1", "sensors", "held_out"]
    print(f"Set: `{exam}`\n")
    print(f"| Condition | `round8` | Collisions | `{v}` | Collisions | Difference | Only `{v}` succeeds / only `round8` (p) | "
          f"Only `{v}` collides / only `round8` (p) | 95 % upper bound of the collisions | "
          f"4 or 5 segments: `{v}` / `round8` | ms per decision |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    r = {}
    for c in conds:
        a, o = load(v, c, exam), load("round8", c, exam)
        if a is None or o is None:
            print(f"| {c} | unfinished | | | | | | | | | |")
            continue
        s1, s2, p = A.mcnemar(a["ep"], o["ep"])
        x, y, pc, _, sup = A.collisions(a["ep"], o["ep"])
        la = long_manoeuvres(a["ep"], o["ep"])
        r[c] = (a["ok"] - o["ok"], p, sup)
        print(f"| {c} | {o['ok']:.1f} % (n = {o['n']}) | {o['ch']:.1f} % | {a['ok']:.1f} % | {a['ch']:.1f} % | "
              f"{a['ok'] - o['ok']:+.1f} | {s1} / {s2} ({p:.2g}) | {x} / {y} ({pc:.2g}) | {sup:+.2f} | "
              f"{la[3]:.1f} % / {la[4]:.1f} % (n = {la[2]}) | {a['ms']:.0f} against {o['ms']:.0f} |")
    if not all(c in r for c in CRITERION):
        print("\n`base` or `both` is missing: the criterion is not applied yet.")
        return
    completes_more = any(r[c][0] >= STEP and r[c][1] < P_MAX and r[o][0] >= -1.0 for c, o in (CRITERION, CRITERION[::-1]))
    no_collision = all(r[c][2] < 1.0 for c in CRITERION)
    print("\n## Confirmation criterion\n")
    print(f"- Completes more: **{'yes' if completes_more else 'no'}** (`base` {r['base'][0]:+.1f}, p = {r['base'][1]:.2g}; "
          f"`both` {r['both'][0]:+.1f}, p = {r['both'][1]:.2g}).")
    print(f"- Does not collide more: **{'yes' if no_collision else 'no'}** (bounds {r['base'][2]:+.2f} and {r['both'][2]:+.2f}; margin 1).")
    print(f"\nAdopted as the best model: **{'yes' if completes_more and no_collision else 'no'}**.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--confirm", default=None, help="chosen variant: confirmation criterion on the new exam")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.confirm:
        confirm(args.confirm, args.exam)
        return
    D = {(n, c): load(n, c, args.exam) for n in list(PAIRS) + list(PAIRS.values()) for c in CRITERION}
    print(f"Set: `{args.exam}`\n")
    print("| Variant | Policies | Condition | Completed | Collisions | Against the same without long ones | 4 or 5 segments: with / without "
          "(only with / only without) | Against `round8` | Only the variant collides / only the eighth (p) |")
    print("|---|---|---|---|---|---|---|---|---|")
    sa = sb = 0
    for v, par in PAIRS.items():
        for c in CRITERION:
            a, b, o = D[v, c], D[par, c], D["round8", c]
            if a is None or b is None or o is None:
                print(f"| {v} | | {c} | unfinished | | | | | |")
                continue
            la = long_manoeuvres(a["ep"], b["ep"])
            sa, sb = sa + la[0], sb + la[1]
            x, y, pc, _, _ = A.collisions(a["ep"], o["ep"])
            print(f"| {v} | {a['pol']} | {c} | {a['ok']:.1f} % | {a['ch']:.1f} % | {a['ok'] - b['ok']:+.1f} | "
                  f"{la[3]:.1f} % / {la[4]:.1f} % ({la[0]} / {la[1]}, n = {la[2]}) | {a['ok'] - o['ok']:+.1f} | "
                  f"{x} / {y} ({pc:.2g}) |")
    if any(D[k] is None for k in D):
        print("\nResults missing: no rule is applied yet.")
        standalone(args.exam)
        return
    print(f"\n## Do the long policies help?\n\nIn 4- or 5-segment manoeuvres, the three pairs and the two conditions together: "
          f"only the pool with long ones succeeds {sa} / only the same without them {sb} (p = {binomial_p(sa, sb):.2g}). "
          f"**{'Yes' if sa > sb and binomial_p(sa, sb) < P_MAX else 'No'}**.")
    print("\n## Selection (mean of `base` and `both`)\n")
    ref = sum(D["round8", c]["ok"] for c in CRITERION) / 2
    print(f"- round8: {ref:.1f} %; nov_lote: {sum(D['nov_lote', c]['ok'] for c in CRITERION) / 2:.1f} %; "
          f"nov_peq: {sum(D['nov_peq', c]['ok'] for c in CRITERION) / 2:.1f} %")
    cand = []
    for v in PAIRS:
        med = sum(D[v, c]["ok"] for c in CRITERION) / 2
        collides = any((lambda k: k[0] > k[1] and k[2] < P_MAX)(A.collisions(D[v, c]["ep"], D["round8", c]["ep"])) for c in CRITERION)
        cand.append((v, med, D[v, "base"]["pol"], collides))
        print(f"- {v}: {med:.1f} % ({med - ref:+.1f} over round8); collides more: {'yes' if collides else 'no'}.")
    best = max(c[1] for c in cand)
    g = min((c for c in cand if best - c[1] < TIE), key=lambda c: (c[2], -c[1]))
    passes = g[1] - ref >= STEP and not g[3]
    print(f"\nChosen: **{g[0]}** ({g[1]:.1f} %, {g[2]} policies). Proceeds to the exam: **{'yes' if passes else 'no'}** "
          f"({g[1] - ref:+.1f} points over round8; {STEP} required).")
    standalone(args.exam)


if __name__ == "__main__":
    main()
