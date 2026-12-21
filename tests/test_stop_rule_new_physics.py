"""Experiment 35: recalibrating the collision warning of the stop rule from traces (no torch or MuJoCo)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/35_rule_new_physics"))
sys.path.insert(0, str(ROOT / "experiments/21_latent"))

import calibrate as ca  # noqa: E402


def episode_record(ok, collides, collisions, score=20.0):
    return {"ok": ok, "collides": collides, "stopped": 0, "n_dec": len(collisions),
            "tr_score": ";".join(f"{score:.2f}" for _ in collisions), "tr_crash": "".join(str(c) for c in collisions)}


def test_interleave_and_trim(tmp_path):
    for k, long_manoeuvres in enumerate([(10, 20, 30), (4, 6)]):
        with open(tmp_path / f"trazas_{k:02d}.jsonl", "w", encoding="utf-8") as f:
            for n in long_manoeuvres:
                f.write(json.dumps({**episode_record(1, 0, [0] * n), "proc": k}) + "\n")
    eps = ca.episodes(tmp_path)
    assert [(e["n_dec"], e["proc"]) for e in eps] == [(10, 0), (4, 1), (20, 0), (6, 1), (30, 0)]
    # 10 + 4 decisions = 7 s; with 0.1 minutes (6 s) the first two fit (the one that crosses the limit is kept whole)
    assert [e["n_dec"] for e in ca.truncate(eps, 0.1)] == [10, 4]
    assert len(ca.truncate(eps, None)) == 5


def test_counts_match_rule():
    eps = [episode_record(1, 0, [0, 2, 2, 0, 0]),  # the current rule (2, 2) stops here: one completion is lost
           episode_record(1, 0, [0, 2, 0, 2, 0]),  # never two in a row
           episode_record(0, 1, [0, 3, 3, 3, 0]),  # collides: the current rule avoids it
           episode_record(1, 0, [1, 1, 1, 1, 1])]  # a single model
    a = ca.counts(eps, 2, 2)
    assert (a["stops"], a["loses"], a["avoids"], a["n_ok"], a["n_crash"]) == (0.5, 1 / 3, 1, 3, 1)
    b = ca.counts(eps, 2, 1)
    assert (b["stops"], b["loses"], b["avoids"]) == (0.75, 2 / 3, 1)
    c = ca.counts(eps, 3, 3)
    assert (c["stops"], c["loses"], c["avoids"]) == (0.25, 0.0, 1)
    d = ca.counts(eps, 0, 1)  # no collision warning: only the score, which never drops here
    assert (d["stops"], d["loses"], d["avoids"]) == (0.0, 0.0, 0)
    # a low score also counts (abort=-42), with any warning
    assert ca.counts([episode_record(1, 0, [0, 0, 0], score=-50.0)], 0, 1)["loses"] == 1.0


def test_select():
    table = [{"m": 0, "k": 1, "stops": 0.0, "loses": 0.0, "avoids": 0},
             {"m": 2, "k": 2, "stops": 0.30, "loses": 0.20, "avoids": 9},
             {"m": 2, "k": 4, "stops": 0.10, "loses": 0.05, "avoids": 6},
             {"m": 3, "k": 4, "stops": 0.08, "loses": 0.02, "avoids": 6},
             {"m": 3, "k": 8, "stops": 0.02, "loses": 0.0, "avoids": 1}]
    ref = {"stops": 0.10, "loses": 0.05}
    # r1: the one that avoids most without losing more than in the field; tie on avoided -> the one that loses least
    assert (ca.choose(table, ref, "r1")["m"], ca.choose(table, ref, "r1")["k"]) == (3, 4)
    # r2: the one that stops most without stopping more than in the field (does not look at outcomes)
    assert (ca.choose(table, ref, "r2")["m"], ca.choose(table, ref, "r2")["k"]) == (2, 4)
    # if not even the score alone fits, the one that loses least / stops least
    none_fit = [dict(t, loses=t["loses"] + 0.5, stops=t["stops"] + 0.5) for t in table]
    assert ca.choose(none_fit, ref, "r1")["k"] in (1, 8) and ca.choose(none_fit, ref, "r1")["loses"] == 0.5
    assert ca.choose(none_fit, ref, "r2")["stops"] == 0.5


def test_spec_and_grid():
    assert ca.spec(2, 2) == "plan=0:im=10:pick=min:veto=-12:abort=-42:collision=2:crash_k=2"
    assert ca.spec(0, 1) == "plan=0:im=10:pick=min:veto=-12:abort=-42"
    assert ca.CURRENT in ca.GRID and (0, 1) in ca.GRID and len(ca.GRID) == 25


def test_main_writes_rule(tmp_path, monkeypatch):
    for name, eps in (("field", [episode_record(1, 0, [0, 2, 2, 0])] + [episode_record(1, 0, [0] * 6)] * 9),  # the current rule loses 1 in 10
                        ("f", [episode_record(1, 0, [2, 2, 2, 0])] * 3 + [episode_record(0, 1, [3, 3, 3, 3])] * 2 + [episode_record(1, 0, [0] * 5)] * 5)):
        (tmp_path / name).mkdir()
        with open(tmp_path / name / "trazas_00.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in eps)
    monkeypatch.setattr(ca, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["calibrate.py", "--traces", "f", "--field", "field", "--mode", "r1", "--out", "r.json"])
    ca.main()
    d = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    # in f the current rule loses 3 of 8; those that wait for 4 consecutive decisions only stop the collisions
    assert d["actual"]["loses"] == 3 / 8 and d["chosen"]["loses"] <= 0.1 and d["chosen"]["avoids"] == 2
    assert d["spec"].endswith(f"collision={d['chosen']['m']}:crash_k={d['chosen']['k']}")
