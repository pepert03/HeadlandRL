"""Choices of experiment 39 in development, with the rules of the README (fixed before measuring).

  python experiments/39_revision/choose.py opt    -> runs/rev39/chosen_opt.txt   (options of the variant)
  python experiments/39_revision/choose.py lat    -> runs/rev39/chosen_lat.txt   (name; empty if there is no candidate)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs/rev39"
OPT = {"opt_a": "ng=0.95:safe_steps=50", "opt_b": "ng=0.95:safe_steps=300", "opt_c": "ng=1.0:safe_steps=50",
       "opt_d": "ng=0.95:safe_steps=80:clearance=0.3", "opt_e": "ng=0.9:safe_steps=50"}
LATENT = ["t20", "t50", "t20i"]
CONDS = ["base", "sensors", "mj1", "mj2", "mj1s"]


def read(system: str, conds: list, ex: str = "dev_set_v2", root: Path = OUT_DIR) -> dict:
    """{(condition, id): (feasible, completes, completes in <= 5 segments, crashes)}"""
    v = lambda x: str(x).lower() in ("1", "1.0", "true")  # noqa: E731
    out = {}
    for c in conds:
        with open(root / system / c / f"exam_{ex}" / "episodes.csv", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ok = v(r["success"]) and not v(r["collided"])
                out[c, r["id"]] = (v(r["feasible"]), ok, ok and float(r["segments"]) <= 5, v(r["collided"]))
    return out


def sign_test(a: list, b: list, scen_ids: list) -> tuple[int, float]:
    """Total difference and exact p by scenario: the differences of one scenario change sign together."""
    d: dict = {}
    for x, y, e in zip(a, b, scen_ids):
        d[e] = d.get(e, 0) + int(x) - int(y)
    d = [abs(k) if k else 0 for k in d.values()], sum(d.values())
    weights, t = [w for w in d[0] if w], d[1]
    dist = {0: 1.0}
    for w in weights:
        n: dict = {}
        for s, p in dist.items():
            for q in (s + w, s - w):
                n[q] = n.get(q, 0.0) + p / 2
        dist = n
    return t, min(1.0, sum(p for s, p in dist.items() if abs(s) >= abs(t)))


def figures(A: dict) -> tuple[float, float, float]:
    P = [r for r in A.values() if r[0]]
    return 100 * sum(r[1] for r in P) / len(P), 100 * sum(r[2] for r in P) / len(P), 100 * sum(r[3] for r in A.values()) / len(A)


def opt() -> None:
    F = []
    for n in OPT:
        e, e5, c = figures(read(n, ["base", "mj1"]))
        print(f"{n}: completes {e:.1f} %, in <= 5 segments {e5:.1f} %, crashes {c:.1f} %")
        F.append((n, e, c))
    best = max(f[1] for f in F)
    n = min((f for f in F if f[1] > best - 1.0), key=lambda f: f[2])[0]
    print("CHOSEN:", n)
    (OUT_DIR / "chosen_opt.txt").write_text(OPT[n])


def lat() -> None:
    R = read("ss10_r", CONDS)
    print("ss10_r: completes %.1f, in <= 5 segments %.1f, crashes %.1f" % figures(R))
    r, val = figures(R), {}
    feasible = [k for k in R if R[k][0]]
    for n in LATENT:
        try:
            A = read(n, CONDS)
        except FileNotFoundError as e:
            print(f"{n}: missing {e.filename}")
            continue
        f = figures(A)
        t5, p5 = sign_test([A[k][2] for k in feasible], [R[k][2] for k in feasible], [k[1] for k in feasible])
        tc, pc = sign_test([A[k][3] for k in R], [R[k][3] for k in R], [k[1] for k in R])
        ok_ = f[0] >= r[0] - 1.0 and not (tc > 0 and pc < 0.05) and t5 > 0 and p5 < 0.05
        print("%s: completes %.1f, in <= 5 segments %.1f, crashes %.1f" % (n, *f), f"| segments p={p5:.2g}, crashes {tc:+d} p={pc:.2g} ->", "VALID" if ok_ else "not valid")
        if ok_:
            val[n] = f[1]
    sin = {n: v for n, v in val.items() if n != "t20i"}
    el = max(sin, key=sin.get) if sin else ""
    if "t20i" in val and (not el or val["t20i"] >= sin[el] + 1.0):
        el = "t20i"
    print("CHOSEN:", el or "none")
    (OUT_DIR / "chosen_lat.txt").write_text(el)


if __name__ == "__main__":
    {"opt": opt, "lat": lat}[sys.argv[1]]()
