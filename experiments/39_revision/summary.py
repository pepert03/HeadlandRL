"""Figures of experiment 39 for the paper: by block, with a sign test by scenario and Holm adjustment.

  python experiments/39_revision/summary.py v12 | v13 | ppo
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import choose as e  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
ALL = "base sensors held_out both mj1 mj2 mj1s mjr mjb mjl mjlr".split()
GROUPS = {"own": ALL[:4], "field no noise": ["mj1", "mj2"], "field noise": ["mj1s"], "field (3)": ALL[4:7],
          "actuators": ["mjr"], "mud": ["mjb"], "hillside": ["mjl"], "slope+act": ["mjlr"]}


def holm(ps: list) -> list:
    o, m, out = np.argsort(ps), 0.0, [0.0] * len(ps)
    for i, k in enumerate(o):
        m = max(m, min(1.0, (len(ps) - i) * ps[k]))
        out[k] = m
    return out


def table(root: Path, ex: str, systems: list) -> dict:
    D = {}
    for s in systems:
        try:
            D[s] = e.read(s, ALL, ex, root)
        except FileNotFoundError as err:
            print("missing", s, "->", Path(err.filename).relative_to(root))
    for k, label in ((0, "completes"), (1, "in <= 5 segments"), (2, "crashes")):
        print(f"\n{label:16s}" + "".join(f"{s[-12:]:>13s}" for s in D))
        for c in ALL + list(GROUPS):
            cs = GROUPS.get(c, [c])
            print(f"{c:16s}" + "".join(f"{e.figures({q: v for q, v in d.items() if q[0] in cs})[k]:13.1f}" for d in D.values()))
    return D


def pairs(D: dict, a: str, b: str, k: int, gr: list) -> None:
    """k: 1 complete, 2 complete in <= 5 segments, 3 crash."""
    if a not in D or b not in D:
        return
    R = []
    for g in gr:
        q = [x for x in D[a] if x[0] in GROUPS[g] and (k == 3 or D[a][x][0])]
        t, p = e.sign_test([D[a][x][k] for x in q], [D[b][x][k] for x in q], [x[1] for x in q])
        R.append((g, 100 * t / len(q), p))
    for (g, d, p), h in zip(R, holm([r[2] for r in R])):
        print(f"  {['', 'completes', '<=5 segs', 'crashes'][k]:10s} {a} - {b} | {g:16s} {d:+6.1f}  p={p:.2g}  Holm={h:.2g}")


def main() -> None:
    what = sys.argv[1]
    G = ["own", "field no noise", "field noise", "actuators", "mud", "hillside", "slope+act"]
    if what == "v12":
        D = table(ROOT / "runs/final36", "eval_set_v12", ["opt", "mppi", "round8", "round8_nocorr", "ss10_r", "ss10_r_b", "ss10_r_c"])
        for k in (1, 2, 3):
            print()
            for a, b in (("ss10_r", "opt"), ("opt", "mppi"), ("round8_nocorr", "opt"), ("ss10_r_b", "round8"), ("ss10_r_c", "round8"),
                         ("ss10_r_b", "round8_nocorr"), ("ss10_r_c", "round8_nocorr")):
                pairs(D, a, b, k, G)
    elif what == "v13":
        D = table(ROOT / "runs/final39", "eval_set_v13", ["classical", "mppi", "opt", "round8", "round8_nocorr", "ss10_r", "candidate", "candidate_nostop"])
        for k in (1, 2, 3):
            print()
            for b in ("round8", "round8_nocorr", "ss10_r", "mppi", "opt"):
                pairs(D, "candidate", b, k, G)
    else:
        for k in range(3):
            D = e.read(f"oracles/E_pert_mj30/seed_{k}", ALL, "eval_set_v12", ROOT / "runs/final36")
            print("PPO seed", k, {g: tuple(round(v, 1) for v in e.figures({q: v for q, v in D.items() if q[0] in cs})) for g, cs in GROUPS.items()})


if __name__ == "__main__":
    main()
