"""Animated gallery: several manoeuvres of a policy at once, in a grid.

Automatically picks the most mutually different manoeuvres among the
successful episodes (farthest-point selection on normalised features) and
animates them in sync.

  --source exam:     scenarios from the exam set (vineyard and vehicle
                     vary). Features: headland, spacing, alleys, segments.
  --source vehicles: nominal vineyard and vehicles sampled from the training
                     ranges. Features: L, delta_max, tau_v, tau_delta, segments.
  --source nominal:  only the nominal scenario (the step A one).
With --tractors each panel uses a different drawing and colour.
If --out ends in .pdf (or .png), only the end of the manoeuvre is saved as a still figure (for the thesis), and
--en uses the compact caption layout meant for still figures.

Usage:
  uv run python scripts/gallery_gif.py --model runs/B/seed_0/best_model.zip --config configs/train_B.yaml \\
      --source exam --out docs/media/gallery_B.gif
  uv run python scripts/gallery_gif.py --model runs/C/seed_0/best_model.zip --config configs/train_C.yaml \\
      --source vehicles --tractors --out docs/media/gallery_C.gif
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from headland_rl.config import build_env, load_config
from headland_rl.envs.geometry import start_pose
from headland_rl.envs.params import CropParams, DomainRanges, EpisodeParams, VehicleParams
from headland_rl.viz import PALETTE, VEHICLE_PALETTES, VEHICLE_SHAPES, VehicleArtist, draw_scene, split_by_direction
from visualize_policy import rollout


def exam_candidates(path: str, regimes: list[str]) -> list[dict]:
    data = json.load(open(path, encoding="utf-8"))
    out = []
    for s in data["scenarios"]:
        if s["regime"] in regimes and s["feasible"]:
            p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]),
                              crop=CropParams(**s["params"]["crop"]))
            out.append({"params": p, "start": s["start"]})
    return out


def vehicle_candidates(n: int, seed: int) -> list[dict]:
    rng, r = np.random.default_rng(seed), DomainRanges()
    out = []
    for _ in range(n):
        v = VehicleParams(L=rng.uniform(*r.L), delta_max_deg=rng.uniform(*r.delta_max_deg),
                          tau_v=rng.uniform(*r.tau_v), tau_delta=rng.uniform(*r.tau_delta))
        p = EpisodeParams(vehicle=v, crop=CropParams())
        out.append({"params": p, "start": list(start_pose(p))})
    return out


def nominal_candidates() -> list[dict]:
    p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams())
    return [{"params": p, "start": list(start_pose(p))}]


def real_segments(st: np.ndarray, dt: float, min_len: float = 0.25) -> int:
    """Segments in which the vehicle travels at least `min_len` metres.

    With min_len=0.8 it counts the manoeuvre segments; with 0.2, also the short
    final adjustment shuffles (the policy sometimes aligns with the goal through
    small nudges back and forth, as when parking).
    """
    v = st[:, 3]
    moving = np.abs(v) > 0.05
    runs, cur, dist = [], 0, 0.0
    for vi, m in zip(v, moving):
        if not m:
            continue
        sgn = 1 if vi > 0 else -1
        if sgn != cur and dist >= min_len:
            runs.append(cur)
            dist = 0.0
        elif sgn != cur:
            dist = 0.0
        cur = sgn
        dist += abs(vi) * dt
    if dist >= min_len:
        runs.append(cur)
    merged = [r for i, r in enumerate(runs) if i == 0 or r != runs[i - 1]]
    return max(len(merged), 1)


def features(rec: dict, source: str) -> np.ndarray:
    p, seg = rec["params"], rec["segments"]
    if source == "exam":
        return np.array([p.crop.headland_width, p.crop.row_spacing, p.crop.n_lanes, seg], dtype=float)
    v = p.vehicle
    return np.array([v.L, v.delta_max_deg, v.tau_v, v.tau_delta, seg], dtype=float)


def most_diverse(recs: list[dict], k: int, source: str) -> list[dict]:
    """Farthest-point selection: starts with the manoeuvre with the most segments."""
    X = np.array([features(r, source) for r in recs])
    X = (X - X.min(0)) / (np.ptp(X, 0) + 1e-9)
    chosen = [int(np.argmax(X[:, -1]))]
    while len(chosen) < min(k, len(recs)):
        d = np.min(np.linalg.norm(X[:, None] - X[chosen][None], axis=2), axis=1)
        chosen.append(int(np.argmax(d)))
    return [recs[i] for i in chosen]


def caption(rec: dict, source: str, en: bool = False) -> str:
    p, seg = rec["params"], rec["segments"]
    if en:
        segments = f"{seg} segment" + ("s" if seg > 1 else "")
        if rec["adjust"] > 0:
            segments += f" + {rec['adjust']} adjustment" + ("s" if rec["adjust"] > 1 else "")
    else:
        segments = f"{seg} segment" + ("s" if seg > 1 else "")
        if rec["adjust"] > 0:
            segments += f" + {rec['adjust']} adjustment" + ("s" if rec["adjust"] > 1 else "")
    if source in ("exam", "nominal"):
        c = p.crop
        headland_label = "headland"
        return f"{headland_label} {c.headland_width:.1f} m · {c.n_lanes}×{c.row_spacing:.2f} m\n{segments}"
    v = p.vehicle
    if en:  # three short lines: in the still figure the panels are close together
        return (f"L {v.L:.2f} m · δmax {v.delta_max_deg:.0f}° · Rmin {v.r_min:.1f} m\n"
                f"τv {v.tau_v:.2f} s · τδ {v.tau_delta:.2f} s\n{segments}")
    return (f"L {v.L:.2f} m · δmax {v.delta_max_deg:.0f}° (Rmin {v.r_min:.1f} m)\n"
            f"τv {v.tau_v:.2f} s · τδ {v.tau_delta:.2f} s · {segments}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", choices=["exam", "vehicles", "nominal"], default="exam")
    ap.add_argument("--eval-set", default="data/eval/eval_set_v1.json")
    ap.add_argument("--regimes", default="id,ood_geometry,ood_dynamics,ood_joint")
    ap.add_argument("--n-candidates", type=int, default=40, help="vehicles to try (--source vehicles)")
    ap.add_argument("--k", type=int, default=6, help="manoeuvres in the gallery")
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--tractors", action="store_true", help="a different drawing and colour per panel")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--speed", type=float, default=2.0)
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--title", default=None)
    ap.add_argument("--en", action="store_true", help="compact caption layout for still figures")
    ap.add_argument("--panel-w", type=float, default=3.3, help="width of each panel [inches]")
    ap.add_argument("--panel-h", type=float, default=4.6, help="height of each panel [inches]")
    ap.add_argument("--font", type=float, default=8, help="font size of the panel titles")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from stable_baselines3 import PPO

    env = build_env(load_config(args.config))
    model = PPO.load(args.model)
    policy = lambda obs: model.predict(obs, deterministic=True)[0]  # noqa: E731
    candidates = (exam_candidates(args.eval_set, args.regimes.split(",")) if args.source == "exam"
             else nominal_candidates() if args.source == "nominal"
             else vehicle_candidates(args.n_candidates, args.seed))
    recs = []
    for c in candidates:
        rec = rollout(env, policy, 0, {"params": c["params"], "start": c["start"]})
        if rec["info"]["success"] and not rec["info"]["collided"]:
            rec["params"] = c["params"]
            dt = env.unwrapped.dt
            rec["segments"] = real_segments(rec["state"], dt, min_len=0.8)
            rec["adjust"] = max(real_segments(rec["state"], dt, min_len=0.2) - rec["segments"], 0)
            recs.append(rec)
    print(f"{len(recs)}/{len(candidates)} successful episodes")
    sel = most_diverse(recs, args.k, args.source)
    # drawings in rotation and colours without repetition (until the palettes run out)
    rng = np.random.default_rng(args.seed)
    colors = [str(c) for c in rng.permutation(list(VEHICLE_PALETTES))]
    style_seq = [(VEHICLE_SHAPES[k % len(VEHICLE_SHAPES)], colors[k % len(colors)])
                 for k in range(len(sel))]

    rows = math.ceil(len(sel) / args.cols)
    fig, axes = plt.subplots(rows, args.cols, figsize=(args.panel_w * args.cols, args.panel_h * rows),
                             facecolor="white")
    axes = np.atleast_1d(axes).ravel()
    panels = []
    for k, (ax, rec) in enumerate(zip(axes, sel)):
        p, goal, st = rec["params"], rec["goal"], rec["state"]
        draw_scene(ax, p, float(goal[0]))
        shape, palette_name = style_seq[k] if args.tractors else ("classical", "red")
        VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.9, ghost=True).update(*goal, 0.0)
        VehicleArtist(ax, p.vehicle, zorder=4, alpha=0.25, shape=shape, palette=palette_name).update(*rec["state"][0, :3], 0.0)
        fwd = st[:, 3] >= -0.01
        pf, pr = split_by_direction(st[:, :2], fwd)
        tf, = ax.plot([], [], color=PALETTE["path"], lw=2.6, zorder=5, solid_capstyle="round")
        tr, = ax.plot([], [], color=PALETTE["path"], lw=2.6, ls=(0, (2, 1.5)), zorder=5)
        car = VehicleArtist(ax, p.vehicle, zorder=6, shape=shape, palette=palette_name)
        # view cropped to the manoeuvre area (12 m headlands would make the
        # tractor tiny); the full plot width is kept
        crop = p.crop
        y_top = min(st[:, 1].max() + p.vehicle.L + p.vehicle.front_overhang + 0.6,
                    crop.headland_width + crop.y_margin_top + 0.15)
        ax.set_ylim(-2.8, y_top)
        ax.set_title(caption(rec, args.source, args.en), fontsize=args.font, color="#333")
        panels.append((st, pf, pr, tf, tr, car))
    for ax in axes[len(sel):]:
        ax.axis("off")
    if args.title:
        fig.suptitle(args.title, fontsize=args.font + 2, color="#333")
    fig.tight_layout()
    if Path(args.out).suffix in (".pdf", ".png"):  # still figure: the end of each manoeuvre
        for st, pf, pr, tf, tr, car in panels:
            tf.set_data(pf[:, 0], pf[:, 1])
            tr.set_data(pr[:, 0], pr[:, 1])
            car.update(*st[-1, :3], st[-1, 4])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, bbox_inches="tight", dpi=200)
        print(f"-> {args.out}")
        return

    n = max(len(p[0]) for p in panels)
    frames = list(range(0, n, args.every)) + [n - 1] * 12

    def draw(i):
        arts = []
        for st, pf, pr, tf, tr, car in panels:
            j = min(i, len(st) - 1)
            tf.set_data(pf[: j + 1, 0], pf[: j + 1, 1])
            tr.set_data(pr[: j + 1, 0], pr[: j + 1, 1])
            arts += [tf, tr, *car.update(*st[j, :3], st[j, 4])]
        return arts

    base = env.unwrapped
    interval = 1000 * base.dt * args.every / args.speed
    anim = FuncAnimation(fig, draw, frames=frames, interval=interval, blit=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    anim.save(args.out, writer=PillowWriter(fps=max(1, round(1000 / interval))), dpi=args.dpi)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
