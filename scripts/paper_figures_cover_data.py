"""Cases for figure 1: the 10 E_pert policies in the nominal vineyard from slightly skewed starts (within the start
noise of the exams). The paths are saved to pick one with clean turns and some collisions.

  python scripts/paper_figures_cover_data.py -> runs/paper_figures/cover.pkl
"""
from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import numpy as np

import gallery_gif as G
from headland_rl.envs.geometry import check_footprint_collision, footprint_points
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
from stable_baselines3 import PPO

env = G.build_env(G.load_config(str(ROOT / "configs/train_E_pert.yaml")))
b = env.unwrapped
networks = [PPO.load(str(ROOT / f"runs/E_pert/seed_{s}/best_model.zip")) for s in range(10)]
rng = np.random.default_rng(1)
cases = []
for k in range(14):
    start = [float(rng.normal(0, .15)), float(rng.normal(0, .15)), math.pi / 2 + math.radians(float(rng.normal(0, 5)))]
    L, dm, H = [(1.69, 26.0, 6.0), (1.69, 24.0, 5.0)][k % 2]
    p = EpisodeParams(vehicle=VehicleParams(L=L, delta_max_deg=dm), crop=CropParams(headland_width=H))
    if check_footprint_collision(*start, p)[0]:
        continue
    R = []
    for s, net in enumerate(networks):
        r = G.rollout(env, lambda o: net.predict(o, deterministic=True)[0], 0, {"params": p, "start": start})
        S, i, contact_point, after = r["state"], r["info"], None, None
        if i["collided"]:
            for q in (S[-1],):
                P = footprint_points(*q[:3], p)
                bad_points = [(x, y) for x, y in P[:, :2] if (y < 0 and abs(x - round(x / 2.5) * 2.5) > 1.0) or y > H + 1]
                contact_point = bad_points[len(bad_points) // 2] if bad_points else None
        elif i["success"]:
            after, m = [], b._measure
            b._measure = lambda: (m(), after.append(b._state.copy()))[0]
            b.continue_into_lane(2.6)
            del b._measure
            after = np.array(after).reshape(-1, 5)
        R.append({"s": s, "S": S, "ok": bool(i["success"] and not i["collided"]), "collides": bool(i["collided"]), "contact_point": contact_point, "after": after,
                  "segments": G.real_segments(S, b.dt, min_len=.2)})
    cases.append({"params": p, "ini": start, "R": R})
    print(k, np.round(start, 2), H, " ".join(f"{'ok' if r['ok'] else 'X' if r['collides'] else 't'}{r['segments']}" for r in R), flush=True)
    pickle.dump(cases, open(ROOT / "runs/paper_figures/cover.pkl", "wb"))
