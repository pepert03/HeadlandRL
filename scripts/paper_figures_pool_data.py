"""Figure 1, panel (b): the whole turn of each policy in the planner's pool (round 8: 70 policies + 10 for
oblique row ends) from the same start as the chosen case in cover.pkl.

  python scripts/paper_figures_pool_data.py -> runs/paper_figures/pool.pkl
Conditions not available locally (e.g. E_pert_obl, which is on CESGA) are skipped with a warning.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import gallery_gif as G
from headland_rl.envs.geometry import footprint_points
from stable_baselines3 import PPO

POOL = ["E_pert", "E_pert_arma", "E_pert_extended", "E_pert_smooth_ft", "E_pert_smooth2_ft", "E_pert_margin", "E", "E_pert_obl"]

env = G.build_env(G.load_config(str(ROOT / "configs/train_E_pert.yaml")))
b = env.unwrapped
case = next(q for q in pickle.load(open(ROOT / "runs/paper_figures/cover.pkl", "rb")) if sum(r["collides"] for r in q["R"]) == 3)
p, start, H = case["params"], case["ini"], case["params"].crop.headland_width
R = []
for cond in POOL:
    paths = [ROOT / f"runs/{cond}/seed_{s}/best_model.zip" for s in range(10)]
    if not all(r.exists() for r in paths):
        print("missing", cond, flush=True)
        continue
    for s, path in enumerate(paths):
        net = PPO.load(str(path), device="cpu")
        r = G.rollout(env, lambda o: net.predict(o, deterministic=True)[0], 0, {"params": p, "start": start})
        S, i, contact_point = r["state"], r["info"], None
        if i["collided"]:
            P = footprint_points(*S[-1][:3], p)
            bad_points = [(x, y) for x, y in P[:, :2] if (y < 0 and abs(x - round(x / 2.5) * 2.5) > 1.0) or y > H + 1]
            contact_point = bad_points[len(bad_points) // 2] if bad_points else None
        R.append({"cond": cond, "s": s, "S": S, "ok": bool(i["success"] and not i["collided"]), "collides": bool(i["collided"]), "contact_point": contact_point})
        print(cond, s, "ok" if R[-1]["ok"] else "X" if R[-1]["collides"] else "t", flush=True)
pickle.dump({"ini": start, "R": R}, open(ROOT / "runs/paper_figures/pool.pkl", "wb"))
print(len(R), "policies;", sum(r["ok"] for r in R), "succeed,", sum(r["collides"] for r in R), "collide")
