"""Local test of the optimiser, with the cached Hybrid A* paths (those of experiments/38_mppi/try_local.py).

  python experiments/39_revision/try_local.py 0,50,100 "ng=0.95" [--mj]
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/39_revision"), str(ROOT / "experiments/38_mppi"), str(ROOT / "scripts"), str(ROOT / "src")]
import importlib.util  # noqa: E402

import trajopt  # noqa: E402
from evaluate_regimes import run_episode  # noqa: E402

s = importlib.util.spec_from_file_location("probar38", ROOT / "experiments/38_mppi/try_local.py")
p38 = importlib.util.module_from_spec(s)
s.loader.exec_module(p38)
trajopt.plan = p38.plan
from headland_rl.config import build_env, load_config  # noqa: E402

cfg = load_config(str(ROOT / "configs/train_F_pert.yaml"))
mj = {"physics": "mujoco", "terrain_level": 1.0} if "--mj" in sys.argv else {}
env = build_env(cfg, unmodeled_level=0.5, **mj)
pol = trajopt.make_policy(env, sys.argv[2])
E = {e["id"]: e for e in json.load(open(ROOT / "data/eval/dev_set_v2.json", encoding="utf-8"))["scenarios"]}
for i in map(int, sys.argv[1].split(",")):
    t = time.time()
    r = run_episode(env, pol, E[i])
    print(i, E[i]["regime"], "feasible" if r["feasible"] else "INFEASIBLE", "OK" if r["success"] else "CRASH " + r["reason"] if r["collided"] else "TIMEOUT",
          f"t{r['time_s']:.1f} segments {r['segments']} (ref {r['ref_segments']}) replans {r['replans']} stopped {r['frac_stopped']:.2f} plan {r['ms_plan']:.0f} ms "
          f"opt {r['ms_opt']:.0f} ms x{r['n_opt']} ok {r['frac_opt_ok']:.2f} A* {r['s_astar']:.0f} s end {r['chosen']} total {time.time() - t:.0f} s", flush=True)
