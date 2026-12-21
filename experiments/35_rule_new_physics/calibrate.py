"""Experiment 35: recalibrate the crash warning of the stopping rule in a new physics (README).

With the traces of a few minutes of driving WITHOUT a rule in the new physics (library scenarios, recorded with
experiments/34_latent_new_physics/record.py and `trace=1`) we know at which decision any rule would have
stopped (rule.first_trigger). The number of models that must imagine a crash (m) and for how many consecutive
decisions (k) is chosen; the score (veto=-12, abort=-42) is not touched.

  r1 (with outcomes): the one that would have avoided most crashes without losing more completed manoeuvres,
     proportionally, than the rule of experiment 33 loses in the field.
  r2 (without outcomes): the one that would have stopped most often without stopping more, as a proportion of
     episodes, than the rule of experiment 33 in the field. It does not use how any episode ended.

  uv run python experiments/35_rule_new_physics/calibrate.py --traces runs/latent35/traces/mjl \
      --field runs/latent35/traces/field --minutes 30 --mode r1 --out runs/latent35/rules/r1_30_mjl.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "21_latent"))
from stop_rule import StopRule, first_trigger  # noqa: E402

DT_DEC = 0.5
VETO, ABORTS = -12.0, -42.0
CURRENT = (2, 2)  # the one from experiment 33
GRID = [(0, 1)] + [(m, k) for m in (1, 2, 3) for k in range(1, 9)]  # (0, 1) = no crash warning
BASE_SPEC = "plan=0:im=10:pick=min"


def episodes(folder: Path) -> list[dict]:
    """Episodes from all the traces, interleaved: the first of each process, then the second..., as if the
    processes were a single vehicle driving in order."""
    per = []
    for f in sorted(Path(folder).glob("trazas_*.jsonl")):
        with open(f, encoding="utf-8") as h:
            per.append([json.loads(x) for x in h if x.strip()])
    assert per, f"no traces in {folder}"
    out = []
    for i in range(max(len(p) for p in per)):
        out += [p[i] for p in per if i < len(p)]
    return out


def truncate(eps: list[dict], minutes: float | None) -> list[dict]:
    """The first episodes up to `minutes` of driving (the one crossing the limit is included whole)."""
    if minutes is None:
        return eps
    out, s = [], 0.0
    for e in eps:
        if s >= minutes * 60.0:
            break
        out.append(e)
        s += e["n_dec"] * DT_DEC
    return out


def make_rule(m: int, k: int) -> StopRule:
    return StopRule(veto=VETO, abort=ABORTS, collision=m, crash_k=k)


def spec(m: int, k: int) -> str:
    s = f"{BASE_SPEC}:veto={VETO:g}:abort={ABORTS:g}"
    return s + (f":collision={m}:crash_k={k}" if m > 0 else "")


def counts(eps: list[dict], m: int, k: int) -> dict:
    """What rule (m, k) would have done in these episodes, driven without a rule."""
    r = make_rule(m, k)
    stops = loses = avoids = 0
    for e in eps:
        scores = [float(x) for x in e["tr_score"].split(";")] if e["tr_score"] else []
        collisions = [int(c) for c in e["tr_crash"]]
        i, _ = first_trigger(r, scores, collisions)
        if i >= 0:
            stops += 1
            loses += int(e["ok"])
            avoids += int(e["collides"])  # optimistic, as in experiment 33: while braking it may still crash
    n_ok, n_ch = sum(e["ok"] for e in eps), sum(e["collides"] for e in eps)
    return {"m": m, "k": k, "stops": stops / len(eps), "loses": loses / max(n_ok, 1), "avoids": avoids,
            "n": len(eps), "n_ok": n_ok, "n_crash": n_ch}


def choose(table: list[dict], ref: dict, mode: str) -> dict:
    """r1: the one avoiding most crashes with `loses` <= that of the reference; tie-break, the one losing least and
    then the one stopping most. r2 does not look at how episodes end: the one stopping most with `stops` <= that
    of the reference; tie-break, the one requiring more models and more consecutive decisions. If none fits
    (the score alone already exceeds the reference), the one losing least (r1) or stopping least (r2)."""
    if mode == "r1":
        ok = [t for t in table if t["loses"] <= ref["loses"] + 1e-12]
        if not ok:
            return min(table, key=lambda t: (t["loses"], -t["avoids"]))
        return max(ok, key=lambda t: (t["avoids"], -t["loses"], t["stops"]))
    ok = [t for t in table if t["stops"] <= ref["stops"] + 1e-12]
    if not ok:
        return min(table, key=lambda t: (t["stops"], -t["m"], -t["k"]))
    return max(ok, key=lambda t: (t["stops"], t["m"], t["k"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, help="traces without a rule in the physics being calibrated")
    ap.add_argument("--field", required=True, help="traces without a rule in the field (all of them: they give the reference)")
    ap.add_argument("--minutes", type=float, default=None, help="minutes of the new physics that are used")
    ap.add_argument("--mode", choices=("r1", "r2"), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    field = episodes(ROOT / args.field)
    ref = counts(field, *CURRENT)
    eps = truncate(episodes(ROOT / args.traces), args.minutes)
    table = [counts(eps, m, k) for m, k in GRID]
    best = choose(table, ref, args.mode)
    current = next(t for t in table if (t["m"], t["k"]) == CURRENT)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {"mode": args.mode, "traces": args.traces, "minutes": args.minutes,
            "minutes_used": sum(e["n_dec"] for e in eps) * DT_DEC / 60.0, "field_reference": ref,
            "actual": current, "chosen": best, "spec": spec(best["m"], best["k"]), "table": table}
    out.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{args.out}: {len(eps)} episodes ({info['minutes_used']:.1f} min); field with the current rule: stops "
          f"{100 * ref['stops']:.1f} %, loses {100 * ref['loses']:.1f} %; here the current one stops {100 * current['stops']:.1f} %, "
          f"loses {100 * current['loses']:.1f} %, avoids {current['avoids']} of {current['n_crash']} -> chosen "
          f"collision={best['m']} k={best['k']}: stops {100 * best['stops']:.1f} %, loses {100 * best['loses']:.1f} %, "
          f"avoids {best['avoids']}")


if __name__ == "__main__":
    main()
