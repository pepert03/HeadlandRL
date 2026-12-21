"""Paths for the top-view figures (scripts/paper_figures_topview.py). 16 Dec 2026.

  python scripts/paper_figures_topview_data.py   -> runs/paper_figures/topview.pkl

A, B and C: the same policies, vineyards and vehicles as in scripts/gallery_gif.py. The vehicle now starts inside
the alley: a row follower drives it to the headland, the policy performs the turn and the follower drives it into the
next alley (all simulated). The overview diagram has no code or data: its geometry is read from the original PDF.
"""
from __future__ import annotations

import math
import pickle
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np

DATA_DIR = ROOT / "runs/paper_figures"


def policy(model: str, config: str, source: str, k: int) -> list[dict]:
    import gallery_gif as G
    from paper_figures_data import follow_alley
    from stable_baselines3 import PPO

    env = G.build_env(G.load_config(str(ROOT / config)))
    net = PPO.load(str(ROOT / model))
    pol = lambda obs: net.predict(obs, deterministic=True)[0]  # noqa: E731
    cand = (G.exam_candidates(str(ROOT / "data/eval/eval_set_v1.json"), ["id", "ood_geometry", "ood_dynamics", "ood_joint"])
            if source == "exam" else G.nominal_candidates() if source == "nominal" else G.vehicle_candidates(40, 7))
    b, recs = env.unwrapped, []

    def evaluate(r):
        r["segments"] = G.real_segments(r["state"], b.dt, min_len=0.8)
        r["adjust"] = max(G.real_segments(r["state"], b.dt, min_len=0.2) - r["segments"], 0)
        return r
    for c in cand:
        r = G.rollout(env, pol, 0, {"params": c["params"], "start": c["start"]})
        if r["info"]["success"] and not r["info"]["collided"]:
            r["params"], r["start"] = c["params"], c["start"]
            recs.append(evaluate(r))
    out = []
    for r in G.most_diverse(recs, k, source):  # the same panels as the original figure
        orig = (r["segments"], r["adjust"])
        env.reset(seed=0, options={"params": r["params"], "start": [0.0, -2.6, math.pi / 2]})
        before = np.array(follow_alley(b, 0.0))
        q = G.rollout(env, pol, 0, {"params": r["params"], "start": before[-1][:3].tolist()})
        inside = bool(q["info"]["success"] and not q["info"]["collided"])
        if not inside:  # from the alley centre it fails: keep the original turn
            q = G.rollout(env, pol, 0, {"params": r["params"], "start": r["start"]})
            x, y, th = r["start"]  # drives straight to the original start (exact with straight steering)
            before = np.array([[x - s * math.cos(th), y - s * math.sin(th), th, 0.5, 0.0] for s in np.linspace(2.6, 0, 40)])
            ep_params = r["params"]
            from headland_rl.envs.geometry import check_footprint_collision as collides
            from headland_rl.envs.geometry import footprint_points
            print("   straight line without contact:", not any(collides(*e[:3], ep_params, footprint_points(*e[:3], ep_params))[0] for e in before))
        q["params"] = r["params"]
        evaluate(q)
        after, m = [], b._measure
        b._measure = lambda: (m(), after.append(b._state.copy()))[0]
        continues = b.continue_into_lane(2.6)
        del b._measure
        print(source, "original", orig, "now", (q["segments"], q["adjust"]), "from inside", inside, "enters", continues["ok"],
              f"H={r['params'].crop.headland_width:.1f} {r['params'].crop.n_lanes}x{r['params'].crop.row_spacing:.2f} L={r['params'].vehicle.L:.2f}", flush=True)
        out.append({"params": r["params"], "before": before, "S": q["state"], "after": np.array(after).reshape(-1, 5),
                    "segments": q["segments"], "adjust": q["adjust"], "continues": continues["ok"]})
    return out


def oblique() -> list[dict]:
    from headland_rl.classical.hybrid_astar import plan
    from headland_rl.envs.geometry import goal_pose
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    out = []
    for angle in (-20.0, 0.0, 20.0):
        p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams(row_spacing=2.5, headland_width=7.0, n_lanes=2, end_angle_deg=angle))
        P, _ = plan(p, max_exp=150_000, max_segments=5)
        out.append({"params": p, "plan": np.asarray(P), "goal": np.array(goal_pose(p)), "ang": angle})
    return out


def sample_scenarios() -> list:
    from headland_rl.envs.params import CropParams, DomainRanges, VehicleParams
    from headland_rl.envs.randomization import sample_episode_params

    rng = np.random.default_rng(3)  # the same four as in scripts/overleaf_figures.py
    return [sample_episode_params("joint", rng, VehicleParams(), CropParams(), DomainRanges()) for _ in range(4)]


def overview() -> dict:
    """Geometry of graphical_abstract.pdf, in metres (the vehicle is 1.23 m wide)."""
    svg = DATA_DIR / "graphical_abstract.svg"
    subprocess.run(["pdftocairo", "-svg", str(DATA_DIR / "graphical_abstract_original.pdf"), str(svg)], check=True)
    at = lambda s, k: (m.group(1) if (m := re.search(r"(?:^|\s)" + k + r'="([^"]*)"', s)) else None)  # noqa: E731
    col = lambda s: tuple(round(float(x) * 2.55) for x in re.findall(r"([\d.]+)%", s)) if s and s.startswith("rgb") else None  # noqa: E731
    E = []
    for p in re.findall(r"<path ([^>]*?)/>", svg.read_text(encoding="utf-8")):
        m = re.search(r"matrix\(([^)]*)\)", p)
        M = [float(x) for x in re.split("[ ,]+", m.group(1))] if m else [1, 0, 0, 1, 0, 0]
        q = []
        for c, a in re.findall(r"([MLCZ])([^MLCZ]*)", at(p, "d")):
            v = [float(x) for x in a.split()]
            if c != "Z" and len(v) >= 2:
                q.append((M[0] * v[-2] + M[2] * v[-1] + M[4], M[1] * v[-2] + M[3] * v[-1] + M[5]))
        if q:
            E.append({"w": float(at(p, "stroke-width") or 0), "st": col(at(p, "stroke")), "fi": col(at(p, "fill")),
                      "dash": bool(at(p, "stroke-dasharray")), "p": np.array(q)})
    pan, act = [], None
    for e in E:  # each panel starts with the light ground
        if e["fi"] == (233, 220, 195):
            act = []; pan.append(act)
        if act is not None:
            act.append(e)
    out = []
    for k, es in enumerate(pan):
        v = next(e["p"] for e in es if e["fi"] == (242, 242, 242))
        scale = np.ptp(v[:, 0]) / 1.23
        line = es[0]["p"][:, 1].max()
        x0 = v[:, 0].mean() if k < 6 else 669.3
        x0 = (v[:, 0].min() + v[:, 0].max()) / 2
        a = lambda q: np.c_[(q[:, 0] - x0) / scale, (line - q[:, 1]) / scale]  # noqa: E731
        thickness = 1.8 if k < 6 else 2.0
        out.append({"scen": scale, "veh": a(v),
                    "rows": sorted({round(float(a(e["p"])[:, 0].min() + a(e["p"])[:, 0].max()) / 2, 2) for e in es if e["fi"] == (44, 94, 42) and not e["w"]}),
                    "curves": [(e["st"], e["dash"], a(e["p"])) for e in es if e["w"] in (thickness, 4.0) and e["st"] != (255, 255, 255) and e["fi"] is None],
                    "crosses": [a(e["p"]).mean(0) for e in es if e["w"] == 3.2][::2],
                    "hypotheses": [a(e["p"]) for e in es if e["w"] == 1.0 and e["dash"]],
                    "particles": np.array([a(e["p"]).mean(0) for e in es if e["fi"] == (0, 168, 107) and not e["w"]]).reshape(-1, 2),
                    "meta": [a(e["p"]) for e in es if e["w"] == 1.6]})
    return {"panels": out}


if __name__ == "__main__":
    D = {"overview": overview()}
    for k, p in enumerate(D["overview"]["panels"]):
        print(k, f"{p['scen']:.1f} pt/m", "rows", p["rows"], "curves", [(c, d, len(q), q[0].round(2).tolist(), q[-1].round(2).tolist()) for c, d, q in p["curves"]][:3],
              "crosses", len(p["crosses"]), "hip", len(p["hypotheses"]), "part", len(p["particles"]))
    D["A"] = policy("runs/A2/seed_0/best_model.zip", "configs/train_A2.yaml", "nominal", 1)
    D["B"] = policy("runs/B/seed_0/best_model.zip", "configs/train_B.yaml", "exam", 6)
    D["C"] = policy("runs/C/seed_0/best_model.zip", "configs/train_C.yaml", "vehicles", 6)
    D["oblique"], D["scenarios"] = oblique(), sample_scenarios()
    pickle.dump(D, open(DATA_DIR / "topview.pkl", "wb"))
