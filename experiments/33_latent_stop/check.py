"""Functional test for experiment 33: an arbitrary rule, actually driven (`ss10_x`), stops in the same episodes and
at the same decision as the count on the traces of the exam without a rule (`ss10t`) predicts, and the episodes in
which it does not stop end the same. The rule here is not a candidate for anything: it only exercises all the pieces.

  uv run python experiments/33_latent_stop/check.py [--root runs/test33] [--cond mj1]
"""
from __future__ import annotations

import argparse
import csv

import choose as el

RULE = dict(veto=-6.54, abort=-20.0, persists=2, collision=3, crash_k=2)  # the one in lat33_prueba.txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/test33")
    ap.add_argument("--cond", default="mj1")
    ap.add_argument("--exam", default="dev_set_v2")
    args = ap.parse_args()
    eps = el.read(el.ROOT / args.root / "ss10t", [args.exam], (args.cond,))
    with open(el.ROOT / args.root / "ss10_x" / args.cond / f"exam_{args.exam}" / "episodes.csv", newline="") as f:
        real = {int(r["id"]): r for r in csv.DictReader(f)}
    assert len(real) == len(eps)
    n = {0: 0, 1: 0, 2: 0}
    for e, (i, what) in zip(eps, el.apply_rule(eps, RULE)):
        r = real[e["id"]]
        done_flag = 1 if float(r["vetoed"]) == 1 else (2 if float(r["aborted"]) == 1 else 0)
        assert done_flag == what, (e["id"], done_flag, what)
        n[what] += 1
        if what:  # the trace of the exam with the rule ends at the decision where it stops, and up to there it is the same
            assert int(float(r["n_dec"])) == i + 1, (e["id"], r["n_dec"], i)
            score = [float(x) for x in r["tr_score"].split(";")]
            assert all(abs(a - b) < 0.011 for a, b in zip(score, e["score"][:i + 1])), e["id"]
            assert r["tr_crash"] == "".join(str(c) for c in e["collision"][:i + 1]), e["id"]
        else:
            completes = r["success"] in el.V and r["collided"] not in el.V
            assert completes == e["completes"] and (r["collided"] in el.V) == e["collides"], e["id"]
    ch = sum(int(c) for e in eps for c in e["collision"])
    print(f"checked: {len(eps)} episodes; continues {n[0]}, does not set off {n[1]}, abandons {n[2]}; "
          f"imagined crashes in the traces: {ch} in {sum(len(e['collision']) for e in eps)} decisions")
    assert n[1] + n[2] > 0, "the test rule did not stop any episode: nothing has been checked"


if __name__ == "__main__":
    main()
