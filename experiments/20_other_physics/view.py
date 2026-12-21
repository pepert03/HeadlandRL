"""View a manoeuvre in MuJoCo (experiment 20): interactive window or GIF.

  uv run python experiments/20_other_physics/view.py                       # window; repeats until closed
  uv run python experiments/20_other_physics/view.py --gif runs/physics20/maniobra.gif
  uv run python experiments/20_other_physics/view.py --id 12 --terrain 1 --model round8

By default a single policy drives (the F_pert student). With --model round8 the best model drives, which takes
a few tenths of a second per decision: the window runs somewhat slower than real time.
In the window: dragging with the mouse rotates the camera, the wheel zooms, space pauses.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.config import build_env, load_config  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

STUDENT = "runs/F_pert/seed_0/student_best.pt"


def scene(p: EpisodeParams, goal: np.ndarray) -> str:
    """The vineyard as visual-only geometry: rows, plot boundaries and the entrance of the target alley."""
    c = p.crop
    s, x_goal, tb = c.row_spacing, c.n_lanes * c.row_spacing, np.tan(np.radians(getattr(c, "end_angle_deg", 0.0)))
    g = []
    k = int(np.floor(-c.x_margin / s)) - 1
    while (k + 0.5) * s < x_goal + c.x_margin + s:
        xc = (k + 0.5) * s
        y1 = xc * tb  # where the row ends
        g.append(f'<geom type="box" size="{c.row_width / 2} {c.crop_depth / 2} 0.75" pos="{xc} {y1 - c.crop_depth / 2} 0.75" '
                 f'contype="0" conaffinity="0" rgba="0.2 0.5 0.2 1"/>')
        k += 1
    top, x0, x1 = c.headland_width + c.y_margin_top, -c.x_margin, x_goal + c.x_margin
    edge_style = 'contype="0" conaffinity="0" rgba="0.85 0.2 0.2 0.6"'
    g.append(f'<geom type="box" size="{(x1 - x0) / 2} 0.05 0.15" pos="{(x0 + x1) / 2} {top} 0.15" {edge_style}/>')
    for x in (x0, x1):
        g.append(f'<geom type="box" size="0.05 {(top + c.crop_depth) / 2} 0.15" pos="{x} {(top - c.crop_depth) / 2} 0.15" {edge_style}/>')
    g.append(f'<geom type="cylinder" size="0.3 0.01" pos="{goal[0]} {goal[1]} 0.01" contype="0" conaffinity="0" '
             f'rgba="1 0.85 0.1 1"/>')
    g.append(f'<geom type="box" size="0.04 0.6 0.01" pos="{goal[0]} {goal[1] - 0.6} 0.012" contype="0" conaffinity="0" '
             f'rgba="1 0.85 0.1 1"/>')
    return "\n".join(g)


def policy(env, model: str):
    if model == "fpert":
        from headland_rl.adaptation import load_student

        return load_student(str(ROOT / STUDENT), True)
    import glob

    import rollout

    assert model == "round8", model
    extra = "+".join(sorted(glob.glob("runs/E_pert_obl/seed_*/best_model.zip"))).replace("\\", "/")
    return rollout.make_policy(env, f"{STUDENT}:pool=all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+"
                                    "E_pert_margin+E:model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:"
                                    "manoeuvres=reverse23:lazy=0.05:segments=5:w_switch=0.03:begin=1:residual=1:"
                                    f"extra={extra}")


def set_camera(cam, p: EpisodeParams) -> None:
    c = p.crop
    cam.lookat[:] = (c.n_lanes * c.row_spacing / 2, c.headland_width / 2 - 0.5, 0.0)
    cam.distance = 1.7 * max(c.headland_width + 5.0, c.n_lanes * c.row_spacing + 2 * c.x_margin)
    cam.azimuth, cam.elevation = 90.0, -55.0


def main() -> None:
    import os

    import mujoco

    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", default="data/eval/dev_set_v2.json")
    ap.add_argument("--id", type=int, default=None, help="scenario (by default, the first feasible one)")
    ap.add_argument("--terrain", type=float, default=1.0)
    ap.add_argument("--model", default="fpert", choices=["fpert", "round8"])
    ap.add_argument("--gif", help="save the manoeuvre as a GIF instead of opening the window")
    ap.add_argument("--repeats", type=int, default=0, help="repetitions in the window (0 = until it is closed)")
    args = ap.parse_args()
    os.chdir(ROOT)
    scenarios = json.load(open(args.exam, encoding="utf-8"))["scenarios"]
    scenario = next(s for s in scenarios if (s["id"] == args.id if args.id is not None else s["feasible"]))
    p = EpisodeParams(vehicle=VehicleParams(**scenario["params"]["vehicle"]), crop=CropParams(**scenario["params"]["crop"]))
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5, physics="mujoco",
                    terrain_level=args.terrain)
    b = env.unwrapped
    pol = policy(env, args.model)

    def restart():
        from headland_rl.envs.geometry import goal_pose

        obs, info = env.reset(seed=scenario["id"], options={"params": p, "start": scenario["start"],
                                                         "mirror": bool(scenario.get("mirror", False)),
                                                         "mujoco_scene": scene(p, goal_pose(p))})
        return obs, info

    obs, info = restart()
    t = info["terrain"]
    print(f"scenario {scenario['id']} ({scenario['regime']}), {p.crop.n_lanes} alley(s), headland of {p.crop.headland_width:.1f} m; "
          f"terrain: grip {t['mu']:.2f}, slope {t['slope_deg']:.1f} degrees", flush=True)

    if args.gif:
        from PIL import Image

        ren = mujoco.Renderer(b._physics.m, 480, 720)
        cam = mujoco.MjvCamera()
        set_camera(cam, p)
        frames, done = [], False
        while not done:
            ren.update_scene(b._physics.d, cam)
            if b._steps % 2 == 0:
                frames.append(Image.fromarray(ren.render()))
            obs, _, term, trunc, info = env.step(pol(obs))
            done = term or trunc
        ren.update_scene(b._physics.d, cam)
        frames += [Image.fromarray(ren.render())] * 10
        out = Path(args.gif)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
        ended = "completed" if info["success"] and not info["collided"] else ("collision" if info["collided"] else "unfinished")
        print(f"{ended} in {info['steps'] * b.dt:.1f} s -> {out}")
        return

    import mujoco.viewer

    n = 0
    while args.repeats == 0 or n < args.repeats:
        with mujoco.viewer.launch_passive(b._physics.m, b._physics.d) as v:
            set_camera(v.cam, p)
            done = False
            while v.is_running() and not done:
                t0 = time.perf_counter()
                obs, _, term, trunc, info = env.step(pol(obs))
                done = term or trunc
                v.sync()
                time.sleep(max(b.dt - (time.perf_counter() - t0), 0.0))
            ended = "completed" if info["success"] and not info["collided"] else ("collision" if info["collided"] else "unfinished")
            print(f"{ended} in {info['steps'] * b.dt:.1f} s", flush=True)
            t_end = time.perf_counter()
            while v.is_running() and time.perf_counter() - t_end < 3.0:
                v.sync()
                time.sleep(0.05)
            if not v.is_running():
                return
        n += 1
        obs, info = restart()  # new model: the window is reopened with it


if __name__ == "__main__":
    main()
