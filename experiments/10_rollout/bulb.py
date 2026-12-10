"""Bulb turn frente a fishtail en el mismo escenario del examen (sin perturbaciones).

Izquierda: lo que hace el mejor modelo (simulado). Derecha: el bulb turn que planifica Hybrid A* solo hacia delante,
recorrido sobre el camino planificado a velocidad maxima (radio de giro real, sin el retardo de los actuadores). El
seguidor clasico no consigue seguir estos bulbs: se sale por el lateral o no entra en la calle.

  uv run python experiments/10_rollout/bulb.py --ids 182,134 --out docs/media/bulb_vs_fishtail.gif
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402


def episodio(env, pol, s, p):
    b = env.unwrapped
    obs, _ = env.reset(seed=s["id"], options={"params": p, "start": s["start"]})
    st, done = [b._state.copy()], False
    while not done:
        obs, _, term, trunc, info = env.step(pol(obs))
        done = term or trunc
        st.append(b._state.copy())
    ok = info["success"] and not info["collided"]
    return np.array(st), ("completa" if ok else ("choca" if info["collided"] else "sin tiempo")), b.get_goal()


def bulb(p, start):
    """Camino solo hacia delante de Hybrid A* recorrido a 0,83 m/s; volante segun la curvatura."""
    from headland_rl.classical.hybrid_astar import plan

    for m in (0.2, 0.1, 0.0):
        poses, _ = plan(p, start=start, max_segments=1, margin=m, max_exp=100_000)
        if poses is not None:
            break
    ds = np.hypot(*np.diff(poses[:, :2], axis=0).T)
    s_acc = np.concatenate([[0], np.cumsum(ds)])
    t = np.arange(0, s_acc[-1], 0.083)
    xy = np.stack([np.interp(t, s_acc, poses[:, i]) for i in (0, 1)], 1)
    th = np.interp(t, s_acc, np.unwrap(poses[:, 2]))
    k = np.gradient(th) / np.maximum(np.gradient(t), 1e-6)
    return np.column_stack([xy, th, np.full(len(t), 0.83), np.arctan(k * p.vehicle.L)]), s_acc[-1]


def main() -> None:
    import torch

    torch.set_num_threads(1)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
    from headland_rl.viz import PALETTE, VehicleArtist, draw_scene, split_by_direction
    from visualizar import ALUMNO, ETAPAS

    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="182,134")
    ap.add_argument("--out", default="docs/media/bulb_vs_fishtail.gif")
    a = ap.parse_args()
    ids = [int(x) for x in a.ids.split(",")]
    esc = {s["id"]: s for s in json.load(open(ROOT / "data/eval/eval_set_v1.json"))["scenarios"]}
    env = build_env(load_config(str(ROOT / "configs/train_F_pert.yaml")), unmodeled_level=0.0)
    mejor = rollout.make_policy(env, f"{ALUMNO}:{ETAPAS[-1][1]}")
    filas = []
    for sid in ids:
        s = esc[sid]
        p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))
        st, res, goal = episodio(env, mejor, s, p)
        print(f"id {sid} fishtail: {res}, {len(st) * 0.1:.0f} s", flush=True)
        filas.append((sid, "Mejor modelo: fishtail", st, f"{res} en {len(st) * 0.1:.0f} s", goal, p))
        st0 = env.unwrapped._state[:3].copy() * 0 + np.asarray(st[0, :3])
        sb, lon = bulb(p, st0)
        print(f"id {sid} bulb: {lon:.1f} m, ~{len(sb) * 0.1:.0f} s", flush=True)
        filas.append((sid, "Bulb turn planificado (solo adelante)", sb,
                      f"{lon:.1f} m: unos {len(sb) * 0.1:.0f} s a velocidad máxima", goal, p))
    fig, axes = plt.subplots(len(ids), 2, figsize=(7.6, 4.6 * len(ids)), facecolor="white")
    pan = []
    for ax, (sid, nombre, st, res, goal, p) in zip(np.atleast_2d(axes).ravel(), filas):
        draw_scene(ax, p, float(goal[0]))
        VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
        c, v = p.crop, p.vehicle
        ax.set_ylim(-3.0, c.headland_width + c.y_margin_top + 0.15)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{nombre}\nesc. {sid}: cabecera {c.headland_width:.1f} m, salto {c.n_lanes} x {c.row_spacing:.1f} m,"
                     f" radio {v.r_min:.1f} m\n{res}", fontsize=8, color="#333")
        pf, pr = split_by_direction(st[:, :2], st[:, 3] >= -0.01)
        tf, = ax.plot([], [], color=PALETTE["path"], lw=2.4, zorder=5)
        tr, = ax.plot([], [], color=PALETTE["path"], lw=2.4, ls=(0, (2, 1.5)), zorder=5)
        pan.append((st, pf, pr, tf, tr, VehicleArtist(ax, v, zorder=6)))
    fig.suptitle("Fishtail (con marcha atrás, discontinua) frente a bulb turn (solo adelante)", fontsize=10,
                 color="#222")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    n = max(len(x[0]) for x in pan)
    frames = list(range(0, n, 3)) + [n - 1] * 20

    def draw(i):
        arts = []
        for st, pf, pr, tf, tr, car in pan:
            j = min(i, len(st) - 1)
            tf.set_data(pf[: j + 1, 0], pf[: j + 1, 1])
            tr.set_data(pr[: j + 1, 0], pr[: j + 1, 1])
            arts += [tf, tr, *car.update(*st[j, :3], st[j, 4])]
        return arts

    FuncAnimation(fig, draw, frames=frames, interval=75, blit=False).save(
        ROOT / a.out, writer=PillowWriter(fps=13), dpi=75)
    draw(n - 1)
    fig.savefig((ROOT / a.out).with_suffix(".png"), dpi=95)
    print("->", a.out)


if __name__ == "__main__":
    main()
