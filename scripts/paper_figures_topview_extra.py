"""Missing data for the top-view figures (16 Dec 2026, second round of changes).

  python scripts/paper_figures_topview_extra.py  -> runs/paper_figures/topview_extra.pkl

- bulb: bulb turn made of three minimum-radius arcs (geometric, no policy drives it) and the
  narrowest headland in which the whole vehicle fits.
- references: Hybrid A* path of the four example scenarios.
- candidates: what each of the 10 E_pert policies would do in the nominal vineyard (own simulator).
"""
from __future__ import annotations

import math
import pickle
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import numpy as np

DATA_DIR = ROOT / "runs/paper_figures"


def arc(p, R, angle, sign, ds=.03):
    """Arc of radius R and angle ang from pose p; signo +1 to the left."""
    n = max(int(R * angle / ds), 2)
    t = np.linspace(0, angle, n)
    x, y, th = p
    cx, cy = x - sign * R * math.sin(th), y + sign * R * math.cos(th)
    a = th + sign * t
    return np.c_[cx + sign * R * np.sin(a), cy - sign * R * np.cos(a), a]


def bulb_turn():
    from headland_rl.envs.geometry import check_footprint_collision, footprint_points
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    v = VehicleParams()
    R, d = v.r_min, 2.5
    is_clear = lambda P, H: not any(check_footprint_collision(*q, p(H), footprint_points(*q, p(H)))[0] for q in P[::3])  # noqa: E731
    p = lambda H: EpisodeParams(vehicle=v, crop=CropParams(row_spacing=d, headland_width=float(H), n_lanes=1, x_margin=4.0, y_margin_top=0.0))  # noqa: E731

    def three_arcs(ys, ye):
        """Left, right, left between (0, ys) facing up and (d, ye) facing down."""
        c1, c3 = np.array([-R, ys]), np.array([d + R, ye])
        m, w = (c1 + c3) / 2, c3 - c1
        h = math.sqrt(4 * R * R - w @ w / 4)
        c2 = m + h * np.array([-w[1], w[0]]) / np.linalg.norm(w)
        a1 = math.atan2(c2[1] - c1[1], c2[0] - c1[0])
        a3 = math.pi - math.atan2(c2[1] - c3[1], c2[0] - c3[0])
        P = [arc((0.0, ys, math.pi / 2), R, a1, 1)]
        P.append(arc(P[-1][-1], R, math.pi + a1 + a3, -1))
        P.append(arc(P[-1][-1], R, a3, 1))
        P = np.vstack(P)
        assert abs(P[-1, 0] - d) < .02 and abs(P[-1, 1] - ye) < .02, P[-1]
        straight = lambda x, y0, y1, th: np.array([[x, y, th] for y in np.linspace(y0, y1, int(abs(y1 - y0) / .03) + 1)[:-1]]).reshape(-1, 3)  # noqa: E731
        return np.vstack([straight(0.0, 0.0, ys, math.pi / 2), P, straight(d, ye, 0.0, -math.pi / 2)])

    op = [(footprint_points(*P[np.argmax(P[:, 1])], p(30))[:, 1].max(), ys, ye, P) for ys in np.arange(0, 2, .1) for ye in np.arange(.5, 3, .1)
          if is_clear(P := three_arcs(ys, ye), 30)]
    _, ys, ye, P = min(op, key=lambda q: q[0])
    H = next(h for h in np.arange(6, 16, .1) if is_clear(P, h))
    p = p(H)
    print("ys, ye", ys, ye)
    print("bulb: R", round(R, 2), "minimum headland", round(float(H), 1), "width", P[:, 0].min().round(2), P[:, 0].max().round(2), flush=True)
    return {"params": replace(p, crop=replace(p.crop, y_margin_top=1.0)), "P": P, "H": float(H)}


def references(scenarios):
    from headland_rl.classical.hybrid_astar import plan

    out = []
    for p in scenarios:
        P, n = plan(p, max_exp=150_000, max_segments=5)
        print("reference", None if P is None else len(P), n, flush=True)
        out.append(None if P is None else np.asarray(P))
    return out


def candidates(L=1.69, dmax=26.0):
    import gallery_gif as G
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
    from stable_baselines3 import PPO

    env = G.build_env(G.load_config(str(ROOT / "configs/train_E_pert.yaml")))
    p = EpisodeParams(vehicle=VehicleParams(L=L, delta_max_deg=dmax), crop=CropParams())
    out = []
    for s in range(10):
        net = PPO.load(str(ROOT / f"runs/E_pert/seed_{s}/best_model.zip"))
        r = G.rollout(env, lambda o: net.predict(o, deterministic=True)[0], 0, {"params": p, "start": [0.0, 0.0, math.pi / 2]})
        i = r["info"]
        print("policy", s, {k: i[k] for k in ("success", "collided") if k in i}, r["state"][-1].round(2), flush=True)
        out.append({"s": s, "S": r["state"], "ok": bool(i["success"] and not i["collided"]), "collides": bool(i["collided"])})
    return out


if __name__ == "__main__":
    D = pickle.load(open(DATA_DIR / "topview.pkl", "rb"))
    X = {"bulb": bulb_turn(), "candidates": {k: candidates(*k) for k in ((1.69, 23.0), (1.9, 23.0), (1.9, 21.0))},
         "references": references(D["scenarios"])}
    pickle.dump(X, open(DATA_DIR / "topview_extra.pkl", "wb"))
