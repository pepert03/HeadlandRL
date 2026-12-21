"""Figure of the oblique alley end: the same vineyard with the alley end at -20, 0 and +20 degrees.

Draws the rows (staggered if the angle is not zero), the headland, the start, the goal and, as an example
manoeuvre, the Hybrid A* reference path (the one that decides whether the scenario is feasible). It does not use
any trained model.

  uv run python experiments/11_robustness/oblique_figure.py
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from headland_rl.classical.hybrid_astar import plan  # noqa: E402
from headland_rl.envs.geometry import goal_pose, row_end_tan  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

GREEN, EARTH, BLUE, RED = "#4c8c4a", "#efe6d5", "#1f5fa8", "#c0392b"


def _vehicle(ax, pose, v: VehicleParams, color: str) -> None:
    x, y, th = pose
    a, b, w = -v.rear_overhang, v.L + v.front_overhang, v.width / 2.0
    esq = np.array([[a, -w], [b, -w], [b, w], [a, w]])
    c, s = math.cos(th), math.sin(th)
    ax.add_patch(Polygon(esq @ np.array([[c, s], [-s, c]]) + [x, y], closed=True, fc=color, ec="k", lw=0.8,
                         alpha=0.85, zorder=5))
    ax.annotate("", xy=(x + 1.1 * c, y + 1.1 * s), xytext=(x + 0.2 * c, y + 0.2 * s), zorder=6,
                arrowprops=dict(arrowstyle="-|>", color="w", lw=1.2))


def panel(ax, angle: float, title: str, en: bool = False) -> None:
    crop = CropParams(row_spacing=2.5, headland_width=7.0, n_lanes=2, end_angle_deg=angle)
    p = EpisodeParams(vehicle=VehicleParams(), crop=crop)
    tb, s = row_end_tan(crop), crop.row_spacing
    xg = crop.n_lanes * s
    x0, x1 = -crop.x_margin, xg + crop.x_margin
    border_h = (crop.headland_width + crop.y_margin_top) * math.sqrt(1.0 + tb * tb)
    # headland: the strip between the alley-end line and its parallel
    ax.add_patch(Polygon([[x0, x0 * tb], [x1, x1 * tb], [x1, x1 * tb + border_h], [x0, x0 * tb + border_h]], closed=True,
                         fc=EARTH, ec="none", zorder=0))
    ax.plot([x0, x1], [x0 * tb + border_h, x1 * tb + border_h], color="k", lw=1.5, zorder=2)
    ax.plot([x0, x1], [x0 * tb, x1 * tb], color="k", lw=0.8, ls=":", zorder=2)
    for xx in (x0, x1):
        ax.plot([xx, xx], [xx * tb - crop.crop_depth, xx * tb + border_h], color="0.55", lw=1.0, ls="--", zorder=2)
    # rows: each one ends on the alley-end line at the height of its centre
    k = math.floor(x0 / s)
    while (k + 0.5) * s < x1 + s:
        c = (k + 0.5) * s
        a, b = max(c - crop.row_width / 2, x0), min(c + crop.row_width / 2, x1)
        if b > a:
            ax.add_patch(Polygon([[a, -9.0], [b, -9.0], [b, c * tb], [a, c * tb]], closed=True, fc=GREEN, ec="none",
                                 zorder=1))
        k += 1
    poses, _ = plan(p, max_exp=150_000, max_segments=5)
    if poses is not None:
        poses = np.asarray(poses)
        ax.plot(poses[:, 0], poses[:, 1], color="0.25", lw=1.4, zorder=4)
    g = goal_pose(p)
    _vehicle(ax, (0.0, 0.0, math.pi / 2), p.vehicle, BLUE)
    _vehicle(ax, g, p.vehicle, RED)
    ax.text(0.0, -1.3, "start", ha="center", va="top", fontsize=8, color=BLUE, zorder=7,
            bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    ax.text(g[0], g[1] - 3.2, "goal", ha="center", va="top", fontsize=8, color=RED, zorder=7,
            bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 0.4, x1 + 0.4)
    ax.set_ylim(-6.0, 12.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/media/oblique_row_end.png"))
    ap.add_argument("--end-angle", type=float, default=20.0)
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--en", action="store_true", help="page-sized figure with the paper's titles (report and paper)")
    args = ap.parse_args()
    a = args.end_angle
    if args.en:
        plt.rcParams.update({"font.size": 9})
        fig, axs = plt.subplots(1, 3, figsize=(6.3, 3.6))
        panel(axs[0], -a, f"Row ends at −{a:.0f}°\n(goal further back)", True)
        panel(axs[1], 0.0, "Perpendicular (0°)\n(training so far)", True)
        panel(axs[2], a, f"Row ends at +{a:.0f}°\n(goal further ahead)", True)
    else:
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 5.2))
        panel(axs[0], -a, f"Alley end at −{a:.0f}°\n(the goal lies further back)")
        panel(axs[1], 0.0, "Perpendicular (0°)\n(the usual case)")
        panel(axs[2], a, f"Alley end at +{a:.0f}°\n(the goal lies further ahead)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print("->", args.out)


if __name__ == "__main__":
    main()
