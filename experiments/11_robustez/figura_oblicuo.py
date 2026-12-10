"""Figura del fin de calle oblicuo: el mismo vinedo con el fin de calle a -20, 0 y +20 grados.

Dibuja las filas (escalonadas si el angulo no es cero), la cabecera, la salida, el destino y, como ejemplo de
maniobra, el camino de referencia de Hybrid A* (el que decide si el escenario es posible). No usa ningun modelo
entrenado.

  uv run python experiments/11_robustez/figura_oblicuo.py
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
from headland_rl.envs.geometry import goal_pose, tan_fin  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

VERDE, TIERRA, AZUL, ROJO = "#4c8c4a", "#efe6d5", "#1f5fa8", "#c0392b"


def _vehiculo(ax, pose, v: VehicleParams, color: str) -> None:
    x, y, th = pose
    a, b, w = -v.rear_overhang, v.L + v.front_overhang, v.width / 2.0
    esq = np.array([[a, -w], [b, -w], [b, w], [a, w]])
    c, s = math.cos(th), math.sin(th)
    ax.add_patch(Polygon(esq @ np.array([[c, s], [-s, c]]) + [x, y], closed=True, fc=color, ec="k", lw=0.8,
                         alpha=0.85, zorder=5))
    ax.annotate("", xy=(x + 1.1 * c, y + 1.1 * s), xytext=(x + 0.2 * c, y + 0.2 * s), zorder=6,
                arrowprops=dict(arrowstyle="-|>", color="w", lw=1.2))


def panel(ax, ang: float, titulo: str, en: bool = False) -> None:
    crop = CropParams(row_spacing=2.5, headland_width=7.0, n_lanes=2, end_angle_deg=ang)
    p = EpisodeParams(vehicle=VehicleParams(), crop=crop)
    tb, s = tan_fin(crop), crop.row_spacing
    xg = crop.n_lanes * s
    x0, x1 = -crop.x_margin, xg + crop.x_margin
    borde = (crop.headland_width + crop.y_margin_top) * math.sqrt(1.0 + tb * tb)
    # cabecera: la franja entre la linea de fin de calle y su paralela
    ax.add_patch(Polygon([[x0, x0 * tb], [x1, x1 * tb], [x1, x1 * tb + borde], [x0, x0 * tb + borde]], closed=True,
                         fc=TIERRA, ec="none", zorder=0))
    ax.plot([x0, x1], [x0 * tb + borde, x1 * tb + borde], color="k", lw=1.5, zorder=2)
    ax.plot([x0, x1], [x0 * tb, x1 * tb], color="k", lw=0.8, ls=":", zorder=2)
    for xx in (x0, x1):
        ax.plot([xx, xx], [xx * tb - crop.crop_depth, xx * tb + borde], color="0.55", lw=1.0, ls="--", zorder=2)
    # filas: cada una acaba en la linea de fin de calle a la altura de su centro
    k = math.floor(x0 / s)
    while (k + 0.5) * s < x1 + s:
        c = (k + 0.5) * s
        a, b = max(c - crop.row_width / 2, x0), min(c + crop.row_width / 2, x1)
        if b > a:
            ax.add_patch(Polygon([[a, -9.0], [b, -9.0], [b, c * tb], [a, c * tb]], closed=True, fc=VERDE, ec="none",
                                 zorder=1))
        k += 1
    poses, _ = plan(p, max_exp=150_000, max_segments=5)
    if poses is not None:
        poses = np.asarray(poses)
        ax.plot(poses[:, 0], poses[:, 1], color="0.25", lw=1.4, zorder=4)
    g = goal_pose(p)
    _vehiculo(ax, (0.0, 0.0, math.pi / 2), p.vehicle, AZUL)
    _vehiculo(ax, g, p.vehicle, ROJO)
    ax.text(0.0, -1.3, "start" if en else "salida", ha="center", va="top", fontsize=8, color=AZUL, zorder=7,
            bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    ax.text(g[0], g[1] - 3.2, "goal" if en else "destino", ha="center", va="top", fontsize=8, color=ROJO, zorder=7,
            bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
    ax.set_title(titulo, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 0.4, x1 + 0.4)
    ax.set_ylim(-6.0, 12.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for lado in ax.spines.values():
        lado.set_visible(False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/media/fin_oblicuo.png"))
    ap.add_argument("--angulo", type=float, default=20.0)
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--en", action="store_true", help="textos en ingles y tamano de pagina (memoria y articulo)")
    args = ap.parse_args()
    a = args.angulo
    if args.en:
        plt.rcParams.update({"font.size": 9})
        fig, axs = plt.subplots(1, 3, figsize=(6.3, 3.6))
        panel(axs[0], -a, f"Row ends at −{a:.0f}°\n(goal further back)", True)
        panel(axs[1], 0.0, "Perpendicular (0°)\n(training so far)", True)
        panel(axs[2], a, f"Row ends at +{a:.0f}°\n(goal further ahead)", True)
    else:
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 5.2))
        panel(axs[0], -a, f"Fin de calle a −{a:.0f}°\n(el destino queda más atrás)")
        panel(axs[1], 0.0, "Perpendicular (0°)\n(lo de siempre)")
        panel(axs[2], a, f"Fin de calle a +{a:.0f}°\n(el destino queda más adelante)")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print("->", args.out)


if __name__ == "__main__":
    main()
