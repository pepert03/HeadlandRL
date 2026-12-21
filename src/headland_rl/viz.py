"""Vector drawing of the scene (flat illustration style, top-down view).

Palette and shapes inspired by tractor headland-turn diagrams: grey headland,
earth-coloured rows, dark brown borders, red trajectory. The vehicle is drawn
to the scale of its footprint (rear axle = local origin, x forward) and the
front wheels turn with the steering angle.
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from matplotlib.transforms import Affine2D

from .envs.params import EpisodeParams, VehicleParams

PALETTE = {
    "headland": "#bdbdbd",
    "field": "#c9afa1",
    "border": "#5a1e0a",
    "row": "#7a4a32",
    "vine": "#4f7a3a",
    "vine_dark": "#3c5f2c",
    "path": "#c0392b",
    "ref": "#e8a39b",
    "tyre": "#2b2216",
    "body": "#c0393b",
    "body_dark": "#8e2a2c",
    "cabin": "#2e3a78",
    "seat": "#1a1a1a",
    "metal": "#7d7d7d",
}


def draw_scene(ax, params: EpisodeParams, x_goal: float) -> None:
    """Headland, alleys, vine rows and borders (static)."""
    crop = params.crop
    s, H = crop.row_spacing, crop.headland_width
    x0, x1 = -crop.x_margin, x_goal + crop.x_margin
    y0, y1 = -crop.crop_depth, H + crop.y_margin_top
    ax.set_facecolor("white")
    ax.add_patch(Rectangle((x0, 0), x1 - x0, y1, color=PALETTE["headland"], zorder=0, lw=0))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, -y0, color=PALETTE["field"], zorder=0, lw=0))

    # vine rows between alleys: dark band + vines
    k0, k1 = math.floor(x0 / s), math.ceil(x1 / s)
    for k in range(k0, k1):
        xc = (k + 0.5) * s
        lo, hi = max(xc - crop.row_width / 2, x0), min(xc + crop.row_width / 2, x1)
        if hi <= lo:
            continue
        ax.add_patch(Rectangle((lo, y0), hi - lo, -y0, color=PALETTE["row"], zorder=1, lw=0))
        if lo > x0 and hi < x1:
            for yv in np.arange(-0.5, y0, -1.0):
                r = crop.row_width * 0.45
                ax.add_patch(Circle((xc, yv), r, color=PALETTE["vine"], zorder=2, lw=0))
                ax.add_patch(Circle((xc + r * 0.25, yv - r * 0.2), r * 0.45,
                                    color=PALETTE["vine_dark"], zorder=2, lw=0))

    lw = 3.0
    ax.plot([x0, x1], [0, 0], color=PALETTE["border"], lw=lw, zorder=3, solid_capstyle="butt")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           ec=PALETTE["border"], lw=lw, zorder=3))
    ax.set_xlim(x0 - 0.15, x1 + 0.15)
    ax.set_ylim(y0 - 0.15, y1 + 0.15)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# Vehicle colour palettes (body, dark details, cabin, seat, accent and roof).
# "red" is the original one.
VEHICLE_PALETTES: dict[str, dict[str, str]] = {
    "red": {"body": "#c0393b", "body_dark": "#8e2a2c", "cabin": "#2e3a78",
             "seat": "#1a1a1a", "accent": "#f2c14e", "roof": "#ececec"},
    "green": {"body": "#3f7d3a", "body_dark": "#2c5a29", "cabin": "#1f2a20",
              "seat": "#1a1a1a", "accent": "#f2c230", "roof": "#ece6cc"},
    "blue": {"body": "#2f6db5", "body_dark": "#1f4c82", "cabin": "#1b2a44",
             "seat": "#1a1a1a", "accent": "#ffffff", "roof": "#dfe7f2"},
    "orange": {"body": "#e07b24", "body_dark": "#a9561a", "cabin": "#2b2b2b",
                "seat": "#1a1a1a", "accent": "#3b3b3b", "roof": "#f4efe7"},
    "yellow": {"body": "#e3b22b", "body_dark": "#a9811c", "cabin": "#2b2b2b",
                 "seat": "#1a1a1a", "accent": "#2b2b2b", "roof": "#f6f1df"},
    "grey": {"body": "#8d949b", "body_dark": "#5f666c", "cabin": "#23282d",
             "seat": "#1a1a1a", "accent": "#d9443b", "roof": "#eef0f2"},
}
# Drawing shapes: classic tractor ("classical", open cab), tractor with a closed
# cab ("cab"), narrow vineyard tractor ("vineyard", no cab, with roll bar) and
# compact Twizy-like utility vehicle ("utility").
VEHICLE_SHAPES = ("classical", "cab", "vineyard", "utility")


class VehicleArtist:
    """Top-down vector vehicle; `update(x, y, th, delta)` moves it.

    `shape` selects the drawing (VEHICLE_SHAPES) and `palette` the colour
    (VEHICLE_PALETTES). All of them respect the vehicle footprint (length
    according to its wheelbase) and turn the front wheels with the steering.
    """

    def __init__(self, ax, veh: VehicleParams, zorder: int = 6, alpha: float = 1.0,
                 ghost: bool = False, shape: str = "classical", palette: str = "red"):
        self.ax = ax
        L, W = veh.L, veh.width
        hw, xr, xf = W / 2, -veh.rear_overhang, veh.L + veh.front_overhang
        c = {**PALETTE, **VEHICLE_PALETTES[palette]}
        self._parts: list[tuple[object, tuple[float, float] | None]] = []

        def box(x, y, w, h, color, z, r=0.04, steer=None):
            if ghost:
                p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                   fc="none", ec=PALETTE["path"], lw=1.2, ls=(0, (3, 2)),
                                   alpha=alpha, zorder=z)
            else:
                p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                   fc=color, ec="none", alpha=alpha, zorder=z)
            ax.add_patch(p)
            self._parts.append((p, steer))

        if ghost:  # footprint outline only
            box(xr, -hw, xf - xr, W, None, zorder, r=0.12)
            return
        if shape == "utility":
            self._draw_utility(box, c, L, W, hw, xr, xf, zorder)
            return

        rw_l, rw_w = min(0.66, 0.45 * L), 0.28  # rear wheel
        fw_l, fw_w = min(0.46, 0.30 * L), 0.19  # front wheel
        ry, fy = hw - rw_w / 2, hw - fw_w / 2 - 0.06
        # rear hitch
        box(xr, -0.12, 0.16, 0.24, c["metal"], zorder, r=0.03)
        # front axle
        box(L - 0.03, -fy, 0.06, 2 * fy, c["tyre"], zorder, r=0.02)
        # wheels
        for sgn in (-1, 1):
            box(-rw_l / 2, sgn * ry - rw_w / 2, rw_l, rw_w, c["tyre"], zorder + 1, r=0.07)
            box(L - fw_l / 2, sgn * fy - fw_w / 2, fw_l, fw_w, c["tyre"], zorder + 1, r=0.06,
                steer=(L, sgn * fy))
        # bonnet (from the cab to the front); the vineyard one is narrower
        hood_w = (0.32 if shape == "vineyard" else 0.40) * W
        box(0.35, -hood_w / 2, xf - 0.38, hood_w, c["body"], zorder + 2, r=0.10)
        box(0.40, -hood_w * 0.68, 0.45 * L, hood_w * 1.36, c["body"], zorder + 2, r=0.08)
        stripe = c["accent"] if shape in ("cab", "vineyard") else c["body_dark"]
        box(0.55, -0.025, xf - 0.75, 0.05, stripe, zorder + 3, r=0.02)
        box(xf - 0.16, -hood_w * 0.35, 0.12, hood_w * 0.7, c["body_dark"], zorder + 3, r=0.04)
        # rear mudguards: shorter than the wheel and set inwards, so that
        # the tyre shows in front and behind
        fender_w = 0.22 if shape == "cab" else 0.18
        for sgn in (-1, 1):
            box(-rw_l * 0.36, sgn * (ry - 0.05) - fender_w / 2, rw_l * 0.72, fender_w, c["body"],
                zorder + 2, r=0.07)
        cab_w = 0.62 * W
        if shape == "cab":
            # closed cab seen from above: dark glass and light roof
            box(-0.30, -cab_w * 0.62, 0.86, cab_w * 1.24, c["cabin"], zorder + 3, r=0.10)
            box(-0.24, -cab_w * 0.52, 0.74, cab_w * 1.04, c["roof"], zorder + 4, r=0.08)
            box(0.38, -cab_w * 0.45, 0.06, cab_w * 0.9, c["body_dark"], zorder + 5, r=0.02)
        elif shape == "vineyard":
            # no cab: seat, steering wheel and roll bar behind the seat
            box(-0.14, -cab_w * 0.32, 0.36, cab_w * 0.64, c["seat"], zorder + 3, r=0.08)
            box(0.24, -0.09, 0.08, 0.18, c["seat"], zorder + 3, r=0.04)
            box(-0.26, -cab_w * 0.55, 0.07, cab_w * 1.10, c["body_dark"], zorder + 4, r=0.02)
        else:
            # open cab and seat
            box(-0.22, -cab_w / 2, 0.72, cab_w, c["cabin"], zorder + 3, r=0.10)
            box(-0.12, -cab_w * 0.3, 0.42, cab_w * 0.6, c["seat"], zorder + 4, r=0.06)
            box(0.36, -cab_w * 0.42, 0.08, cab_w * 0.84, c["body"], zorder + 4, r=0.03)

    @staticmethod
    def _draw_utility(box, c, L, W, hw, xr, xf, zorder) -> None:
        """Compact utility vehicle (Twizy-like): full body and windscreen."""
        wl, ww = min(0.42, 0.28 * L), 0.18
        wy = hw - ww / 2
        for sgn in (-1, 1):  # wheels at the corners, protruding at the sides
            box(-wl / 2, sgn * wy - ww / 2, wl, ww, c["tyre"], zorder, r=0.05)
            box(L - wl / 2, sgn * wy - ww / 2, wl, ww, c["tyre"], zorder, r=0.05,
                steer=(L, sgn * wy))
        bw = 0.80 * W
        box(xr + 0.04, -bw / 2, xf - xr - 0.08, bw, c["body"], zorder + 1, r=0.22)
        box(xr + 0.10, -bw * 0.40, 0.20, bw * 0.80, c["body_dark"], zorder + 2, r=0.08)
        box(0.12 * L, -bw * 0.40, 0.50 * L, bw * 0.80, c["roof"], zorder + 2, r=0.12)
        box(0.62 * L, -bw * 0.38, 0.18 * L, bw * 0.76, c["cabin"], zorder + 2, r=0.06)
        box(xf - 0.14, -bw * 0.30, 0.08, bw * 0.60, c["accent"], zorder + 2, r=0.03)

    def update(self, x: float, y: float, th: float, delta: float = 0.0) -> list:
        base = Affine2D().rotate(th).translate(x, y) + self.ax.transData
        for p, steer in self._parts:
            if steer is None:
                p.set_transform(base)
            else:
                p.set_transform(Affine2D().rotate_around(*steer, delta)
                                + Affine2D().rotate(th).translate(x, y) + self.ax.transData)
        return [p for p, _ in self._parts]


def split_by_direction(xy: np.ndarray, fwd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two polylines (forward / reverse) with NaN in the gaps, overlapping at the switch point."""
    f, r = xy.astype(float).copy(), xy.astype(float).copy()
    f[~fwd] = np.nan
    r[fwd] = np.nan
    for i in np.flatnonzero(fwd[1:] != fwd[:-1]):
        f[i:i + 2] = r[i:i + 2] = xy[i:i + 2]
    return f, r
