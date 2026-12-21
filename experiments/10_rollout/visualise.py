"""Animation of the improvements of experiment 10 from F_pert: one column per stage and one row per scenario.

Stages: F_pert alone; rollout with 10 policies; with 70; with the vehicle identified by the filter; and with
recovery manoeuvres (the best). Each row is an exam scenario where a stage fixes what failed in the previous
one. The trajectory colour shows what the vehicle is doing: its own policy, another from the pool,
stopped or backing up to try again.

  uv run python experiments/10_rollout/visualise.py record --ids 0,41,133,43 --level 0.5
  uv run python experiments/10_rollout/visualise.py draw --out docs/media/rollout_improvements.gif
  uv run python experiments/10_rollout/visualise.py gallery --ids 242,108,181,188,219,182,233,163,94       --out docs/media/rollout_gallery.gif   (only the best model, very different scenarios)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

R = "all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E"
FILTER = f"pool={R}:model=filt:hypotheses=4:filt=8:mu_pol=filt"
STAGES = [("F_pert", None),
          ("+ imagine\n10 policies", "pool=all"),
          ("+ 70 policies", f"pool={R}"),
          ("+ identified\nvehicle", FILTER),
          ("+ back up\nand retry", FILTER + ":recup=1:manoeuvres=reverse23")]
MODES = {"own": "#2b6cb0", "otra": "#7b3fa0", "stopped": "#c53030", "reversing": "#dd8a00"}
STUDENT = "runs/F_pert/seed_0/student_best.pt"
CACHE = ROOT / "runs/rollout/visualisation.pkl"


def record(ids: list[int], level: float) -> None:
    import torch

    torch.set_num_threads(1)
    import rollout
    from headland_rl.adaptation import load_student
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    scen_by_id = {s["id"]: s for s in json.load(open(ROOT / "data/eval/eval_set_v1.json"))["scenarios"]}
    env = build_env(load_config(str(ROOT / "configs/train_F_pert.yaml")), unmodeled_level=level)
    b = env.unwrapped
    out = {"level": level, "ids": ids, "stages": [e for e, _ in STAGES], "rec": {}}
    for name, spec in STAGES:
        pol = load_student(STUDENT, True) if spec is None else rollout.make_policy(env, f"{STUDENT}:{spec}")
        for sid in ids:
            s = scen_by_id[sid]
            p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))
            obs, _ = env.reset(seed=sid, options={"params": p, "start": s["start"]})
            st, mode = [b._state.copy()], ["own"]
            done = False
            while not done:
                a = pol(obs)
                if spec is None:
                    m = "own"
                else:
                    t, j = pol.choice
                    m = ("stopped" if t == "stop" else
                         "reversing" if t == "recc" and b._steps - pol.t_rec < pol.rec_sel[2] else
                         "own" if (t == "pol" and j == 0) else "otra")
                obs, _, term, trunc, info = env.step(a)
                done = term or trunc
                st.append(b._state.copy())
                mode.append(m)
            outcome = "success" if info["success"] and not info["collided"] else ("collision" if info["collided"] else "timeout")
            out["rec"][(name, sid)] = {"state": np.array(st), "mode": mode, "res": outcome, "params": p,
                                         "goal": b.get_goal(), "regime": s["regime"]}
            print(f"{name.replace(chr(10), ' '):28s} id {sid}: {outcome} in {len(st) - 1} steps", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(CACHE, "wb"))
    print(f"-> {CACHE}")


def draw_frame(out_path: str, every: int, speed: float, dpi: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    from headland_rl.viz import VehicleArtist, draw_scene

    d = pickle.load(open(CACHE, "rb"))
    stages, ids = d["stages"], d["ids"]
    regimen = {"id": "in distribution", "ood_geometry": "new vineyard", "ood_dynamics": "new vehicle",
               "ood_joint": "new vineyard and vehicle", "feasibility_edge": "feasibility edge"}
    res_txt = {"success": ("✔ completed", "#2f855a"), "collision": ("✖ collision", "#c53030"),
               "timeout": ("⏸ runs out of time", "#975a16")}
    nr, nc = len(ids), len(stages)
    fig, axes = plt.subplots(nr, nc, figsize=(2.75 * nc, 3.05 * nr + 0.9), facecolor="white")
    axes = np.atleast_2d(axes)
    panels = []
    for r, sid in enumerate(ids):
        for c, et in enumerate(stages):
            ax = axes[r, c]
            rec = d["rec"][(et, sid)]
            p, st, goal = rec["params"], rec["state"], rec["goal"]
            draw_scene(ax, p, float(goal[0]))
            VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
            crop = p.crop
            y_top = min(max(st[:, 1].max(), goal[1]) + p.vehicle.L + p.vehicle.front_overhang + 0.6,
                        crop.headland_width + crop.y_margin_top + 0.15)
            ax.set_ylim(-3.2, y_top)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(et, fontsize=10, color="#222", fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"scenario {sid}\n{regimen.get(rec['regime'], rec['regime'])}", fontsize=8.5,
                              color="#333")
            lines = {m: ax.plot([], [], color=col, lw=2.4, zorder=5, solid_capstyle="round")[0]
                      for m, col in MODES.items()}
            car = VehicleArtist(ax, p.vehicle, zorder=6)
            txt = ax.text(0.5, 0.03, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=9,
                          fontweight="bold", zorder=10,
                          bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
            mode = np.array(rec["mode"])
            xy = {m: np.where((mode == m)[:, None], st[:, :2], np.nan) for m in MODES}
            for m in MODES:  # join consecutive segments of different modes
                k = np.flatnonzero(mode[1:] == m) + 1
                xy[m][k - 1] = st[k - 1, :2]
            panels.append((st, xy, lines, car, txt, res_txt[rec["res"]]))
    fig.legend([Line2D([], [], color=c, lw=3) for c in MODES.values()],
               ["own policy", "another policy from the pool", "stopped", "backs up to retry"],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"From the F_pert student to imagining before acting (exam, medium perturbations)",
                 fontsize=12, color="#222")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    n = max(len(pn[0]) for pn in panels)
    frames = list(range(0, n, every)) + [n - 1] * 20

    def draw(i):
        arts = []
        for st, xy, lines, car, txt, (t, col) in panels:
            j = min(i, len(st) - 1)
            for m, ln in lines.items():
                ln.set_data(xy[m][: j + 1, 0], xy[m][: j + 1, 1])
            arts += [*lines.values(), *car.update(*st[j, :3], st[j, 4])]
            if j == len(st) - 1:
                txt.set_text(t)
                txt.set_color(col)
            arts.append(txt)
        return arts

    interval = 1000 * 0.1 * every / speed
    anim = FuncAnimation(fig, draw, frames=frames, interval=interval, blit=False)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(out_path, writer=PillowWriter(fps=max(1, round(1000 / interval))), dpi=dpi)
    draw(n - 1)
    fig.savefig(Path(out_path).with_suffix(".png"), dpi=dpi + 20)
    print(f"-> {out_path} and {Path(out_path).with_suffix('.png')}")


def gallery(ids: list[int], level: float, out_path: str, every: int, speed: float, dpi: int, cols: int = 3) -> None:
    """Records and draws the best model in different scenarios (vineyard and vehicle in each panel's title)."""
    import torch

    torch.set_num_threads(1)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.lines import Line2D

    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
    from headland_rl.viz import VehicleArtist, draw_scene

    scen_by_id = {s["id"]: s for s in json.load(open(ROOT / "data/eval/eval_set_v1.json"))["scenarios"]}
    env = build_env(load_config(str(ROOT / "configs/train_F_pert.yaml")), unmodeled_level=level)
    b = env.unwrapped
    pol = rollout.make_policy(env, f"{STUDENT}:{STAGES[-1][1]}")
    recs = []
    for sid in ids:
        s = scen_by_id[sid]
        p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))
        obs, _ = env.reset(seed=sid, options={"params": p, "start": s["start"]})
        st, mode, done = [b._state.copy()], ["own"], False
        while not done:
            a = pol(obs)
            t, j = pol.choice
            mode.append("stopped" if t == "stop" else
                        "reversing" if t == "recc" and b._steps - pol.t_rec < pol.rec_sel[2] else
                        "own" if (t == "pol" and j == 0) else "otra")
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            st.append(b._state.copy())
        st = np.array(st)
        segments = int(np.sum(np.diff(np.sign(np.where(np.abs(st[:, 3]) > 0.05, st[:, 3], 0))[np.abs(st[:, 3]) > 0.05]) != 0)) + 1
        recs.append({"state": st, "mode": mode, "params": p, "goal": b.get_goal(), "segments": segments,
                     "ok": bool(info["success"] and not info["collided"]), "t": len(st) * b.dt, "id": sid})
        print(f"id {sid}: {'success' if recs[-1]['ok'] else 'failure'} in {len(st) - 1} steps", flush=True)
    # recording saved for the static figures of the report (scripts/overleaf_figures.py)
    pickle.dump({"level": level, "ids": ids, "recs": recs}, open(CACHE.parent / "gallery.pkl", "wb"))
    rows = int(np.ceil(len(recs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 4.3 * rows + 0.6), facecolor="white")
    axes = np.atleast_1d(axes).ravel()
    pan = []
    for ax, rec in zip(axes, recs):
        p, st, goal = rec["params"], rec["state"], rec["goal"]
        draw_scene(ax, p, float(goal[0]))
        VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
        c, v = p.crop, p.vehicle
        y_top = min(st[:, 1].max() + v.L + v.front_overhang + 0.6, c.headland_width + c.y_margin_top + 0.15)
        ax.set_ylim(-3.0, y_top)
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"headland {c.headland_width:.1f} m · skips {c.n_lanes} × {c.row_spacing:.1f} m\n"
                     f"wheelbase {v.L:.2f} m · max. steer {v.delta_max_deg:.0f}° · min. radius {v.r_min:.1f} m\n"
                     f"{rec['segments']} segment{'s' if rec['segments'] > 1 else ''} · {rec['t']:.0f} s",
                     fontsize=8.5, color="#333")
        mode = np.array(rec["mode"])
        xy = {m: np.where((mode == m)[:, None], st[:, :2], np.nan) for m in MODES}
        for m in MODES:
            k = np.flatnonzero(mode[1:] == m) + 1
            xy[m][k - 1] = st[k - 1, :2]
        lines = {m: ax.plot([], [], color=col, lw=2.4, zorder=5, solid_capstyle="round")[0] for m, col in MODES.items()}
        pan.append((st, xy, lines, VehicleArtist(ax, v.vehicle if hasattr(v, "vehicle") else v, zorder=6)))
    for ax in axes[len(recs):]:
        ax.axis("off")
    fig.legend([Line2D([], [], color=c, lw=3) for c in MODES.values()],
               ["own policy", "another policy from the pool", "stopped", "backs up to retry"],
               loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("The best model in different vineyards and vehicles (exam, medium perturbations)", fontsize=12,
                 color="#222")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    n = max(len(x[0]) for x in pan)
    frames = list(range(0, n, every)) + [n - 1] * 20

    def draw(i):
        arts = []
        for st, xy, lines, car in pan:
            j = min(i, len(st) - 1)
            for m, ln in lines.items():
                ln.set_data(xy[m][: j + 1, 0], xy[m][: j + 1, 1])
            arts += [*lines.values(), *car.update(*st[j, :3], st[j, 4])]
        return arts

    interval = 1000 * 0.1 * every / speed
    FuncAnimation(fig, draw, frames=frames, interval=interval, blit=False).save(
        out_path, writer=PillowWriter(fps=max(1, round(1000 / interval))), dpi=dpi)
    draw(n - 1)
    fig.savefig(Path(out_path).with_suffix(".png"), dpi=dpi + 20)
    print(f"-> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["record", "draw", "gallery"])
    ap.add_argument("--ids", default="0,41,133,43")
    ap.add_argument("--level", type=float, default=0.5)
    ap.add_argument("--out", default="docs/media/rollout_improvements.gif")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--dpi", type=int, default=70)
    a = ap.parse_args()
    if a.action == "record":
        record([int(x) for x in a.ids.split(",")], a.level)
    elif a.action == "gallery":
        gallery([int(x) for x in a.ids.split(",")], a.level, a.out, a.every, a.speed, a.dpi)
    else:
        draw_frame(a.out, a.every, a.speed, a.dpi)
