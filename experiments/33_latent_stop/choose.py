"""Experiment 33: choose the stopping rule from the traces of an exam driven WITHOUT a rule (README).

With the trace of each episode (score and imagined crashes at each decision) we know at which decision any rule
would have stopped, and up to there the episode with the rule is identical to the recorded one. So, without driving again:
  - a completed manoeuvre in which the rule fires is lost (exact);
  - a crash before which the rule fires is counted as avoided (optimistic: while braking it may still crash).

  uv run python experiments/33_latent_stop/choose.py --path runs/ensemble33/ss10t --out runs/ensemble33/rule.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "21_latent"))
from stop_rule import StopRule, first_trigger  # noqa: E402

NO_NOISE, WITH_NOISE = ("mj1", "mj2"), ("mj1s",)
# grid of rules (fixed in the README before recording the traces)
VETOES = [None] + [float(u) for u in range(-15, 13)]
ABORTS = [None] + [float(u) for u in range(-45, 6)]
PERSISTS = (1, 2, 4, 6)
COLLISIONS = [(0, 1)] + [(m, k) for m in (1, 2, 3) for k in (1, 2, 4)]
# what the ss10_cal rule costs today on dev_set_v2: completed manoeuvres that are lost (out of 1 074 and 537)
BUDGET = {"no_noise": 19, "with_noise": 8}
V = ("1", "True", "true", "1.0")


def read(path: Path, exams, conds=NO_NOISE + WITH_NOISE) -> list[dict]:
    """Episodes with a trace for one model: one entry per (exam, condition, scenario)."""
    eps = []
    for ex in exams:
        for c in conds:
            p = path / c / f"exam_{ex}" / "episodes.csv"
            if not p.exists():
                raise SystemExit(f"missing {p}")
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    collides = r["collided"] in V
                    eps.append(dict(exam=ex, cond=c, id=int(r["id"]), feasibility=r["feasible"] in V, regimen=r["regime"],
                                    completes=r["success"] in V and not collides, collides=collides,
                                    score=np.array([float(x) for x in r["tr_score"].split(";")]),
                                    collision=np.array([int(x) for x in r["tr_crash"]])))
                    assert len(eps[-1]["score"]) == len(eps[-1]["collision"]) == int(float(r["n_dec"])), (p, r["id"])
    return eps


def family(abort, persists, collision) -> str:
    if collision and abort is not None:
        return "both"
    if collision:
        return "imagined"
    return "score" if persists == 1 else "persistent"


FAMILY_ORDER = ("score", "persistent", "imagined", "both")


def _streak(low: np.ndarray, k: int, start: int) -> np.ndarray:
    """(E,) whether at some point there are k consecutive Trues ending at a decision >= desde. bajo: (E, T)."""
    c = np.zeros(low.shape[0], dtype=np.int32)
    has_any = np.zeros(low.shape[0], dtype=bool)
    for t in range(low.shape[1]):
        c = np.where(low[:, t], c + 1, 0)
        if t >= start:
            has_any |= c >= k
    return has_any


def tables(eps: list[dict]):
    """For each piece of the rule, in which episodes it fires: vetoes (V, E), score (A, E) and crash (C, E)."""
    E, T = len(eps), max(len(e["score"]) for e in eps)
    score = np.full((E, T), np.inf)
    ch = np.zeros((E, T), dtype=np.int32)
    for i, e in enumerate(eps):
        score[i, :len(e["score"])] = e["score"]
        ch[i, :len(e["collision"])] = e["collision"]
    fv = np.stack([np.zeros(E, bool) if u is None else score[:, 0] < u for u in VETOES])
    combos_a = [(None, 1)] + [(u, k) for u in ABORTS[1:] for k in PERSISTS]
    fa = np.stack([np.zeros(E, bool) if u is None else _streak(score < u, k, 1) for u, k in combos_a])
    fc = np.stack([np.zeros(E, bool) if m == 0 else _streak(ch >= m, k, 0) for m, k in COLLISIONS])
    return fv, combos_a, fa, fc


def choose(eps: list[dict], budget: dict | None = None, families=FAMILY_ORDER) -> list[dict]:
    """All the rules of the grid that fit in the budget, from best to worst (README, 'Choose the rule')."""
    pres = BUDGET if budget is None else budget
    f = lambda cond: np.array([cond(e) for e in eps], dtype=np.float64)
    dev = lambda e: e["exam"] == "dev_set_v2"
    m_without = f(lambda e: dev(e) and e["cond"] in NO_NOISE and e["feasibility"] and e["completes"])
    m_with = f(lambda e: dev(e) and e["cond"] in WITH_NOISE and e["feasibility"] and e["completes"])
    m_imp = f(lambda e: e["collides"] and not e["feasibility"])
    m_pos = f(lambda e: e["collides"] and e["feasibility"])
    m_ok = f(lambda e: e["feasibility"] and e["completes"])
    fv, combos_a, fa, fc = tables(eps)
    out = []
    for iv, u0 in enumerate(VETOES):
        for ic, (m, kc) in enumerate(COLLISIONS):
            d = fa | (fv[iv] | fc[ic])[None, :]  # (A, E): the rule fires at some point
            l_without, l_with = d @ m_without, d @ m_with
            fits = (l_without <= pres["no_noise"]) & (l_with <= pres["with_noise"])
            ev_imp, ev_pos, perd = d @ m_imp, d @ m_pos, d @ m_ok
            for ia in np.flatnonzero(fits):
                u, k = combos_a[ia]
                fam = family(u, k, m)
                if fam not in families or (u0 is None and u is None and m == 0):
                    continue
                out.append(dict(veto=u0, abort=u, persists=k, collision=m, crash_k=kc, family=fam,
                                n_crashes_infeas=int(m_imp.sum() - ev_imp[ia]), n_crashes_feas=int(m_pos.sum() - ev_pos[ia]),
                                lost=int(perd[ia]), lost_no_noise=int(l_without[ia]), lost_noise=int(l_with[ia])))
    # fewer crashes in infeasible; then fewer in feasible, fewer completed lost and the simplest family
    out.sort(key=lambda r: (r["n_crashes_infeas"], r["n_crashes_feas"], r["lost"], FAMILY_ORDER.index(r["family"]), r["persists"],
                            r["crash_k"], r["collision"], -1e9 if r["veto"] is None else r["veto"],
                            -1e9 if r["abort"] is None else r["abort"]))
    return out


def apply_rule(eps: list[dict], r: dict) -> list[tuple[int, int]]:
    """Rule r on each episode, with the same code the exam uses: (decision at which it stops, what it does)."""
    rule = StopRule(veto=r["veto"], abort=r["abort"], persists=r["persists"], collision=r["collision"], crash_k=r["crash_k"])
    return [first_trigger(rule, e["score"], e["collision"]) for e in eps]


def summary(eps: list[dict], r: dict) -> dict:
    """Count for rule r by exam and block (what goes into the README tables)."""
    par = apply_rule(eps, r)
    out = {}
    for ex in sorted({e["exam"] for e in eps}):
        for b, conds in (("no_noise", NO_NOISE), ("with_noise", WITH_NOISE)):
            idx = [i for i, e in enumerate(eps) if e["exam"] == ex and e["cond"] in conds]
            feasible = [i for i in idx if eps[i]["feasibility"]]
            imp = [i for i in idx if not eps[i]["feasibility"]]
            p = lambda ii, cond: 100.0 * sum(cond(i) for i in ii) / max(len(ii), 1)
            out[f"{ex}/{b}"] = dict(
                n_pos=len(feasible), n_imp=len(imp),
                completes_no_rule=p(feasible, lambda i: eps[i]["completes"]),
                completes=p(feasible, lambda i: eps[i]["completes"] and par[i][0] < 0),
                crashes_feas_no_rule=p(feasible, lambda i: eps[i]["collides"]), crashes_feas=p(feasible, lambda i: eps[i]["collides"] and par[i][0] < 0),
                crashes_infeas_no_rule=p(imp, lambda i: eps[i]["collides"]), crashes_infeas=p(imp, lambda i: eps[i]["collides"] and par[i][0] < 0),
                no_start_feas=p(feasible, lambda i: par[i][1] == 1), no_start_infeas=p(imp, lambda i: par[i][1] == 1),
                abandons_feas=p(feasible, lambda i: par[i][1] == 2), abandons_infeas=p(imp, lambda i: par[i][1] == 2))
    return out


def text(r: dict) -> str:
    """The rule as exam options (experiments/21_latent/latent.py)."""
    o = []
    if r["veto"] is not None:
        o.append(f"veto={r['veto']:g}")
    if r["abort"] is not None:
        o.append(f"abort={r['abort']:g}")
        if r["persists"] > 1:
            o.append(f"persists={r['persists']}")
    if r["collision"]:
        o.append(f"collision={r['collision']}")
        if r["crash_k"] > 1:
            o.append(f"crash_k={r['crash_k']}")
    return ":".join(o)


def check_equal(a: str, b: str) -> None:
    """Two exams of the same scenarios end the same: same outcome, same time and same score."""
    def rows(d):
        with open(ROOT / d / "episodes.csv", newline="") as f:
            return {r["id"]: r for r in csv.DictReader(f)}
    A, B = rows(a), rows(b)
    assert set(A) == set(B) and A, (len(A), len(B))
    mismatched = [i for i in A if any(A[i][c] != B[i][c] for c in ("success", "collided", "timeout", "vetoed", "aborted"))
           or abs(float(A[i]["time_s"]) - float(B[i]["time_s"])) > 1e-6 or abs(float(A[i]["v_min"]) - float(B[i]["v_min"])) > 1e-3]
    if mismatched:
        raise SystemExit(f"DIFFERENT: {len(mismatched)} of {len(A)} episodes ({mismatched[:8]}) between {a} and {b}")
    print(f"identical: {len(A)} episodes, {a} and {b}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="runs/ensemble33/ss10t", help="exams of the ensemble without a rule and with trace=1")
    ap.add_argument("--exams", default="dev_set_v2,dev_edge_v1")
    ap.add_argument("--conds", default=",".join(NO_NOISE + WITH_NOISE))
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true", help="only checks that everything runs: shows no rule")
    ap.add_argument("--equal", nargs=2, metavar=("A", "B"), default=None,
                    help="checks that two exams (folders with episodes.csv) end the same, episode by episode")
    args = ap.parse_args()
    if args.equal:
        check_equal(*args.equal)
        return
    eps = read(ROOT / args.path, args.exams.split(","), tuple(args.conds.split(",")))
    print(f"{len(eps)} episodes with a trace; infeasible {sum(not e['feasibility'] for e in eps)}, "
          f"of which crash {sum(e['collides'] and not e['feasibility'] for e in eps)}")
    rules = choose(eps)
    if not rules:
        raise SystemExit("no rule fits in the budget")
    if args.dry_run:
        summary(eps, rules[0])
        print(f"dry run: {len(rules)} rules fit; everything runs")
        return
    print(f"{len(rules)} rules fit in the budget {BUDGET}")
    print("\n== the best of each family (crashes in infeasible / in feasible / completed lost)")
    for fam in FAMILY_ORDER:
        r = next((x for x in rules if x["family"] == fam), None)
        if r is not None:
            print(f"  {fam:17s} {text(r):45s} {r['n_crashes_infeas']} / {r['n_crashes_feas']} / {r['lost']}"
                  f" (dev: {r['lost_no_noise']} without noise, {r['lost_noise']} with noise)")
    best = rules[0]
    print("\nCHOSEN:", text(best), "| family:", best["family"])
    current = dict(veto=-6.54, abort=-26.62, persists=1, collision=0, crash_k=1)
    for name, r in (("ss10_cal rule (experiment 31)", current), ("chosen rule", best)):
        print(f"\n== {name}: {text(r)}")
        for k, v in summary(eps, r).items():
            print(f"  {k:22s} completes {v['completes']:.1f} (no rule {v['completes_no_rule']:.1f}) | crashes feas {v['crashes_feas']:.1f} "
                  f"({v['crashes_feas_no_rule']:.1f}) infeas {v['crashes_infeas']:.1f} ({v['crashes_infeas_no_rule']:.1f}) | no start feas "
                  f"{v['no_start_feas']:.1f} infeas {v['no_start_infeas']:.1f} | abandons feas {v['abandons_feas']:.1f} infeas {v['abandons_infeas']:.1f}")
    print("\n== how much is gained paying more or less (description): budget x -> crashes in infeasible for the best rule")
    n_imp = sum(e["collides"] and not e["feasibility"] for e in eps)
    for x in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        t = choose(eps, {"no_noise": int(round(x * BUDGET["no_noise"])), "with_noise": int(round(x * BUDGET["with_noise"]))})
        if t:
            print(f"  x{x:g}: {t[0]['n_crashes_infeas']} of {n_imp} ({text(t[0])})")
    print("\n== half and half (description): chosen with the even scenarios, counted on the odd ones")
    par, odd = [e for e in eps if e["id"] % 2 == 0], [e for e in eps if e["id"] % 2 == 1]
    scale = lambda subset: {b: int(round(BUDGET[b] * sum(e["exam"] == "dev_set_v2" and e["cond"] in c and e["feasibility"] for e in subset)
                                       / max(sum(e["exam"] == "dev_set_v2" and e["cond"] in c and e["feasibility"] for e in eps), 1)))
                          for b, c in (("no_noise", NO_NOISE), ("with_noise", WITH_NOISE))}
    tp = choose(par, scale(par))
    if tp:
        d = apply_rule(odd, tp[0])
        ci = sum(e["collides"] and not e["feasibility"] for e in odd)
        print(f"  {text(tp[0])}: on the odd ones, crashes in infeasible {sum(e['collides'] and not e['feasibility'] and x[0] < 0 for e, x in zip(odd, d))}"
              f" of {ci}; completed lost {sum(e['completes'] and e['feasibility'] and x[0] >= 0 for e, x in zip(odd, d))}")
        d = apply_rule(odd, best)
        print(f"  the one chosen with everything: {sum(e['collides'] and not e['feasibility'] and x[0] < 0 for e, x in zip(odd, d))} of {ci}")
    if args.out:
        o = ROOT / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(dict(chosen=best, planner_options=text(best), budget=BUDGET, n_rules=len(rules),
                                     by_family={f: next((x for x in rules if x["family"] == f), None) for f in FAMILY_ORDER},
                                     summary=summary(eps, best)), indent=1), encoding="utf-8")
        print("->", o)


if __name__ == "__main__":
    main()
