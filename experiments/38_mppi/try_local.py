"""Local test of MPPI on a few scenarios, with the Hybrid A* paths cached on disk (they are the slow part).

  python experiments/38_mppi/try_local.py 100,150,300 "H=30" [--traza] [--mj]
"""
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/38_mppi"), str(ROOT / "scripts"), str(ROOT / "src")]
import mppi  # noqa: E402
import numpy as np  # noqa: E402
from evaluate_regimes import run_episode  # noqa: E402

from headland_rl.config import build_env, load_config  # noqa: E402

CACHE = ROOT / "runs/mppi38/plans"
CACHE.mkdir(parents=True, exist_ok=True)
_plan = mppi.plan


def plan(p, start, **kw):
    key = hashlib.md5(repr((p, np.round(start, 6).tolist(), sorted(kw.items()))).encode()).hexdigest()
    f = CACHE / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    r = _plan(p, start=start, **kw)
    f.write_bytes(pickle.dumps(r))
    return r


mppi.plan = plan

if __name__ == "__main__":
    ids = [int(i) for i in sys.argv[1].split(",")]
    cfg = load_config(str(ROOT / "configs/train_F_pert.yaml"))
    mj = {"physics": "mujoco", "terrain_level": 1.0} if "--mj" in sys.argv else {}
    env = build_env(cfg, unmodeled_level=0.5, **mj)
    pol = mppi.make_policy(env, sys.argv[2])
    b = env.unwrapped

    class Tracer:
        extra = property(lambda self: pol.extra)
        __call__ = lambda self, obs: drive(obs)  # noqa: E731

    def drive(obs):
        a = pol(obs)
        if "--traza" in sys.argv and (b._steps % 5 == 0):
            s = b.measured_state()
            p = pol.plans[0] if pol.plans else None
            print(f"{b._steps:4d} x{s[0]:6.2f} y{s[1]:6.2f} th{np.degrees(s[2]):5.0f} v{s[3]:5.2f} d{np.degrees(s[4]):4.0f} g{b._gear:2d} "
                  f"a[{a[0]:5.2f} {a[1]:5.2f}] " + (f"k{p.k}/{len(p.segs)} i{p.idx}/{len(p.segs[p.k][0])} s{p.segs[p.k][1]:2d} " if p else "no plan ")
                  + f"rep{pol.n_replans} {getattr(pol, 'info', '')}", flush=True)
        return a

    E = {s["id"]: s for s in json.load(open(ROOT / "data/eval/dev_set_v2.json", encoding="utf-8"))["scenarios"]}
    for i in ids:
        t = time.time()
        r = run_episode(env, Tracer(), E[i])
        print(i, E[i]["regime"], "feasible" if r["feasible"] else "infeasible", "OK" if r["success"] else "CRASH " + r["reason"] if r["collided"] else "TIMEOUT",
              f"t{r['time_s']:.1f} segments {r['segments']} (ref {r['ref_segments']}) replans {r['replans']} stopped {r['frac_stopped']:.2f} mean {r['frac_mean']:.2f} "
              f"tracker {r['frac_tracker']:.2f} brake {r['frac_brake']:.2f} {r['ms_plan']:.0f} ms, A* {r['s_astar']:.0f} s, {r['plan']}, total {time.time() - t:.0f} s", flush=True)
