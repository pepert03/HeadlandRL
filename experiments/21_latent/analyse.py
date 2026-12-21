"""Experiment 21: the latent world model against the planner with the hand-written model, in MuJoCo (Q1-Q3 of the README).

  uv run python experiments/21_latent/analyse.py [--exam eval_set_v3] [--curve]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common_exam import ROOT, collisions, success, merge, read, pairs, binomial_p  # noqa: E402

ROOTS = ("runs/latent21", "runs/physics20")
CONDS = ["mj0", "mj1", "mj2", "mj1s"]
SEEDS = (0, 1, 2)
NEW_MODELS = {"lat_plan": "lat_plan_s{}", "lat_pi": "lat_pi_s{}", "lat2_plan": "lat2_plan_s{}", "lat2_pi": "lat2_pi_s{}",
          "lat3_plan": "lat3_plan_s{}", "lat3_pi": "lat3_pi_s{}",
          "lat4_plan": "lat4_plan_s{}", "lat4_pi": "lat4_pi_s{}",
          "lat5f_plan": "lat5f_plan_s{}", "lat5f_pi": "lat5f_pi_s{}",
          "ppo_mj": "oracles/E_pert_mj/seed_{}"}
OLD_MODELS = ["classical", "fpert", "oct_sin", "round8"]


def field(d: dict) -> dict | None:
    """`mj1` and `mj2` pooled."""
    return None if d.get("mj1") is None or d.get("mj2") is None else merge(d["mj1"], d["mj2"])


def compare(a: dict, b: dict) -> str:
    x, y = pairs(a, b, "success", feasible_only=True)
    cx, cy = pairs(a, b, "collided")
    return (f"{success(a) - success(b):+.1f} points, {x} / {y} (p = {binomial_p(x, y):.2g}); collisions {collisions(a):.1f} % against "
            f"{collisions(b):.1f} %, {cx} / {cy} (p = {binomial_p(cx, cy):.2g})")


def verdict_q1(a: dict, b: dict) -> str:
    x, y = pairs(a, b, "success", feasible_only=True)
    cx, cy = pairs(a, b, "collided")
    diff, p = success(a) - success(b), binomial_p(x, y)
    collides_more = cx > cy and binomial_p(cx, cy) < 0.05
    if diff >= 1.5 and p < 0.05 and not collides_more:
        v = "beats"
    elif diff < 0 and p < 0.05:
        v = "falls short"
    else:
        v = "ties"
    if binomial_p(cx, cy) < 0.05:
        v += ", and collides more" if cx > cy else ", and collides less"
    return v


def contributes(a: dict, b: dict) -> bool:
    x, y = pairs(a, b, "success", feasible_only=True)
    cx, cy = pairs(a, b, "collided")
    return (success(a) - success(b) >= 1.5 and binomial_p(x, y) < 0.05) or (cx < cy and binomial_p(cx, cy) < 0.05)


def curve(root: str = "runs/latent21") -> None:
    print("\nEvaluation-driver curve (manoeuvres completed from the real exit, training library):\n")
    print("| Seed | " + " | ".join(f"{h}–{h + 1} h" for h in range(6)) + " | Steps | Updates |")
    print("|---|" + "---|" * 8)
    for s in SEEDS:
        f = ROOT / root / f"seed_{s}" / "progress.csv"
        if not f.exists():
            continue
        rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["tipo"] == "eval"]
        rows = list(csv.DictReader(open(f, encoding="utf-8")))
        cells = []
        for h in range(6):
            subset = [r for r in rows if h <= float(r["hours"]) < h + 1]
            n = sum(int(r["episodes"]) for r in subset)
            cells.append("–" if n == 0 else f"{100 * sum(float(r['success']) * int(r['episodes']) for r in subset) / n:.0f} % ({n})")
        print(f"| {s} | " + " | ".join(cells) + f" | {int(rows[-1]['steps']):,} | {int(rows[-1]['actualizaciones']):,} |"
              .replace(",", " "))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--round", dest="round_", type=int, default=1, choices=[1, 2, 3, 4, 5], help="batch used to answer Q1-Q3")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ex = args.exam
    R = {m: {c: read(m, c, ex, ROOTS) for c in CONDS} for m in OLD_MODELS}
    for m, pattern in NEW_MODELS.items():
        for s in SEEDS:
            R[f"{m}_s{s}"] = {c: read(pattern.format(s), c, ex, ROOTS) for c in CONDS}

    print(f"`{ex}`. Feasible manoeuvres completed and, in brackets, scenarios with a collision.\n")
    print("| Model | " + " | ".join(f"`{c}`" for c in CONDS) + " | `mj1` and `mj2` |")
    print("|---|" + "---|" * (len(CONDS) + 1))

    def cell(d):
        return "–" if d is None else f"{success(d):.1f} % ({collisions(d):.1f} %)"

    median = {}
    for m in NEW_MODELS:
        done_items = [(success(field(R[f"{m}_s{s}"])), s) for s in SEEDS if field(R[f"{m}_s{s}"]) is not None]
        if done_items:
            median[m] = sorted(done_items)[len(done_items) // 2][1] if len(done_items) % 2 else sorted(done_items)[0][1]
        for s in SEEDS:
            d = R[f"{m}_s{s}"]
            mark = " (median)" if median.get(m) == s and len(done_items) > 1 else ""
            print(f"| `{m}`, seed {s}{mark} | " + " | ".join(cell(d[c]) for c in CONDS) + f" | {cell(field(d))} |")
    # lat_pi is compared with the same seed as lat_plan
    LP, LPI = {1: ("lat_plan", "lat_pi"), 2: ("lat2_plan", "lat2_pi"), 3: ("lat3_plan", "lat3_pi"),
               4: ("lat4_plan", "lat4_pi"), 5: ("lat5f_plan", "lat5f_pi")}[args.round_]
    if LP in median:
        median[LPI] = median[LP]
    for m in OLD_MODELS:
        print(f"| `{m}` | " + " | ".join(cell(R[m][c]) for c in CONDS) + f" | {cell(field(R[m]))} |")

    if LP not in median:
        print(f"\nThe exams of `{LP}` are missing.")
    else:
        s = median[LP]
        A = field(R[f"{LP}_s{s}"])
        ms = [float(r["ms_decision"]) for r in A.values() if r.get("ms_decision")]
        print(f"\nMedian seed of `{LP}`: {s}. Time per decision: {sum(ms) / max(len(ms), 1):.0f} ms.")
        print("\n**Q1 · Does it beat the planner with the hand-written model?** (`mj1` and `mj2` pooled)")
        for b in ("round8", "oct_sin"):
            B = field(R[b])
            if B is not None:
                print(f"- against `{b}`: {compare(A, B)} → **{verdict_q1(A, B)}**")
                for c in CONDS:
                    if R[f"{LP}_s{s}"][c] is not None and R[b][c] is not None:
                        print(f"  - `{c}`: {compare(R[f'{LP}_s{s}'][c], R[b][c])}")
        for name, b in (("Q2 · Does imagining in the latent space contribute? (the model planning against its policy alone, same seed)", f"{LPI}_s{s}"),
                          ("Q3 · Does the world model contribute compared with model-free learning? (the model planning against `ppo_mj`)",
                           f"ppo_mj_s{median['ppo_mj']}" if "ppo_mj" in median else None)):
            B = field(R[b]) if b else None
            print(f"\n**{name}**")
            print("- results missing" if B is None else f"- {compare(A, B)} → **{'yes' if contributes(A, B) else 'no'}**")
        for name, m in (("`ppo_mj` (median) against `fpert`", "ppo_mj"),):
            if m in median and field(R["fpert"]) is not None:
                print(f"\nIncidentally, {name}: {compare(field(R[f'{m}_s{median[m]}']), field(R['fpert']))}")
                for b in ("round8", "oct_sin"):
                    print(f"- `ppo_mj` against `{b}`: {compare(field(R[f'{m}_s{median[m]}']), field(R[b]))}")
    if args.curve:
        curve()
        if (ROOT / "runs/latente21b").exists():
            print("\nSecond batch:")
            curve("runs/latente21b")
        if (ROOT / "runs/latent22").exists():
            print("\nExperiment 22 (full size, GPU):")
            curve("runs/latent22")
        if (ROOT / "runs/latent23").exists():
            print("\nExperiment 23 (jumps of up to 6 alleys):")
            curve("runs/latent23")
        if (ROOT / "runs/latent25").exists():
            print("\nExperiment 25 (trained with the estimated vehicle):")
            curve("runs/latent25")


if __name__ == "__main__":
    main()
