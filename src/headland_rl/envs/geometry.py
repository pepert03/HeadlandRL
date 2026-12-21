"""Manoeuvre geometry: start/goal poses, collisions and feasibility."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .params import EpisodeParams


def wrap_angle(a: float) -> float:
    """Wraps an angle to [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def row_end_tan(crop) -> float:
    """Tangent of the row-end angle (0.0 if all rows end at the same height).

    With an oblique row end, the row whose centre is at x ends at y = x * row_end_tan: the rows end
    staggered along a straight line through the start, (0, 0)."""
    a = getattr(crop, "end_angle_deg", 0.0)
    return math.tan(math.radians(a)) if a else 0.0


def headland_limit(px, crop):
    """Height (y) of the outer edge of the valid zone, headland plus margin, at abscissa px.

    The usual case: parallel to the row end. With `edge_angle_deg` (wedge-shaped headland, experiment 30) the
    edge rotates about its mid-manoeuvre point."""
    tb = row_end_tan(crop)
    height = (crop.headland_width + crop.y_margin_top) * math.sqrt(1.0 + tb * tb)
    g = getattr(crop, "edge_angle_deg", None)
    if g is None:
        return px * tb + height
    xm = 0.5 * crop.n_lanes * crop.row_spacing
    return xm * tb + height + (px - xm) * math.tan(math.radians(g))


def is_occupied(px: np.ndarray, py: np.ndarray, crop) -> np.ndarray:
    """Which points are occupied, as a sensor would see them (experiment 30): the rows, the side walls and
    the outer edge of the headland. Matches `check_footprint_collision` except at the far end of the crop:
    the simulator cuts off there (`crop_depth`), but there is nothing physical; the rows continue."""
    s = crop.row_spacing
    x_goal = crop.n_lanes * s
    outside = (py > headland_limit(px, crop)) | (px < -crop.x_margin) | (px > x_goal + crop.x_margin)
    d_center = np.abs(px - np.round(px / s) * s)
    row = (np.floor(px / s) + 0.5) * s  # centre of the row nearest to each point
    return outside | ((py < row * row_end_tan(crop)) & (d_center > (s - crop.row_width) / 2.0))


def start_pose(params: EpisodeParams) -> np.ndarray:
    """Initial pose: exit of the start lane, facing the headland (+y).

    Start lane at x=0, crop line at y=0.
    Returns [x, y, theta] with theta=pi/2.
    """
    return np.array([0.0, 0.0, math.pi / 2.0], dtype=np.float64)


def goal_pose(params: EpisodeParams) -> np.ndarray:
    """Goal pose: entrance of the target lane, facing the crop (-y). With an oblique row end, the
    entrance lies on the line where the rows end."""
    x_goal = params.crop.n_lanes * params.crop.row_spacing
    return np.array([x_goal, x_goal * row_end_tan(params.crop), -math.pi / 2.0], dtype=np.float64)


def pose_errors(
    pose: np.ndarray, goal: np.ndarray
) -> tuple[float, float]:
    """Returns (Euclidean distance [m], absolute angular error [rad])."""
    dpos = float(np.hypot(pose[0] - goal[0], pose[1] - goal[1]))
    dtheta = abs(wrap_angle(float(pose[2]) - float(goal[2])))
    return dpos, dtheta


def nearest_alley_distance(x: float, row_spacing: float) -> float:
    """Lateral distance to the centre of the nearest alley."""
    k = round(x / row_spacing)
    return abs(x - k * row_spacing)


def in_crop_zone(y: float) -> bool:
    return y < 0.0


def check_collision(x: float, y: float, params: EpisodeParams) -> tuple[bool, str]:
    """Checks for collision / leaving the valid zone.

    v0 model (simple and documented):
    - Headland zone 0 <= y <= H: free, except for the outer limits
      x in [-x_margin, x_goal + x_margin], y <= H + y_margin_top.
    - Crop zone y in [-crop_depth, 0): only the corridor around the
      centre of each alley is free. Outside the corridor => collision
      with the vine row.
    - Outside those ranges => left the valid zone ("out_of_bounds").

    Returns (collision: bool, reason: str).
    """
    crop = params.crop
    x_goal = crop.n_lanes * crop.row_spacing

    # General outer limit
    if y > crop.headland_width + crop.y_margin_top:
        return True, "out_of_bounds_top"
    if y < -crop.crop_depth:
        return True, "out_of_bounds_bottom"
    if x < -crop.x_margin or x > x_goal + crop.x_margin:
        return True, "out_of_bounds_side"

    # Headland: everything free within the limits
    if y >= 0.0:
        return False, ""

    # Crop: corridors only
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    if nearest_alley_distance(x, crop.row_spacing) > free_half:
        return True, "vine_row"
    return False, ""


@lru_cache(maxsize=256)
def _footprint_local(
    L: float, front_overhang: float, rear_overhang: float, width: float, ds: float
) -> np.ndarray:
    """Footprint perimeter in vehicle axes (cached by geometry)."""
    xr, xf = -rear_overhang, L + front_overhang
    hw = width / 2.0
    corners = np.array([[xr, -hw], [xf, -hw], [xf, hw], [xr, hw], [xr, -hw]])
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(int(math.ceil(np.hypot(*(b - a)) / ds)), 1)
        t = np.arange(n)[:, None] / n
        pts.append(a + t * (b - a))
    local = np.vstack(pts)
    local.flags.writeable = False
    return local


def footprint_points(
    x: float, y: float, th: float, params: EpisodeParams, ds: float = 0.05
) -> np.ndarray:
    """Points on the perimeter of the vehicle footprint (N, 2).

    (x, y, th) is the rear-axle pose. Sampling the perimeter is enough:
    the vine rows are strips that reach y=0 from the far end of the crop,
    so if they cut the rectangle they also cut its edge.
    `ds` must be smaller than row_width so that no row is skipped.
    """
    veh = params.vehicle
    local = _footprint_local(veh.L, veh.front_overhang, veh.rear_overhang, veh.width, ds)
    c, s = math.cos(th), math.sin(th)
    return np.column_stack([
        x + c * local[:, 0] - s * local[:, 1],
        y + s * local[:, 0] + c * local[:, 1],
    ])


def check_footprint_collision(
    x: float, y: float, th: float, params: EpisodeParams, pts: np.ndarray | None = None
) -> tuple[bool, str]:
    """Like `check_collision`, but for the whole vehicle footprint.

    `pts` allows reusing points already computed by `footprint_points`.
    """
    if pts is None:
        pts = footprint_points(x, y, th, params)
    crop = params.crop
    x_goal = crop.n_lanes * crop.row_spacing
    px, py = pts[:, 0], pts[:, 1]
    tb = row_end_tan(crop)
    wedge = getattr(crop, "edge_angle_deg", None) is not None
    if tb or wedge:
        # Oblique row end. `rel` is the height of each point above the row-end line; the outer headland
        # edge is parallel to it, `headland_width` away measured perpendicularly (except for the wedge-shaped
        # headland, `headland_limit`). Each row ends at the height of that line at its own centre
        # (staggered rows).
        rel = py - px * tb
        if wedge:
            above = py > headland_limit(px, crop)
        else:  # the usual computation, unchanged (past evaluations do not change even in the last decimal)
            above = rel > (crop.headland_width + crop.y_margin_top) * math.sqrt(1.0 + tb * tb)
        if above.any():
            return True, "out_of_bounds_top"
        if (rel < -crop.crop_depth).any():
            return True, "out_of_bounds_bottom"
        if ((px < -crop.x_margin) | (px > x_goal + crop.x_margin)).any():
            return True, "out_of_bounds_side"
        s = crop.row_spacing
        d_center = np.abs(px - np.round(px / s) * s)
        row = (np.floor(px / s) + 0.5) * s  # centre of the row nearest to each point
        if ((py < row * tb) & (d_center > (s - crop.row_width) / 2.0)).any():
            return True, "vine_row"
        return False, ""
    if (py > crop.headland_width + crop.y_margin_top).any():
        return True, "out_of_bounds_top"
    if (py < -crop.crop_depth).any():
        return True, "out_of_bounds_bottom"
    if ((px < -crop.x_margin) | (px > x_goal + crop.x_margin)).any():
        return True, "out_of_bounds_side"
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    d_center = np.abs(px - np.round(px / crop.row_spacing) * crop.row_spacing)
    if ((py < 0.0) & (d_center > free_half)).any():
        return True, "vine_row"
    return False, ""


def footprint_min_row_distance(
    x: float, y: float, th: float, params: EpisodeParams, pts: np.ndarray | None = None
) -> float:
    """Minimum lateral clearance from the footprint to the rows (inf if not in the crop)."""
    if pts is None:
        pts = footprint_points(x, y, th, params)
    crop = params.crop
    tb = row_end_tan(crop)
    if tb:  # oblique row end: next to a row = below where that row ends
        in_crop = pts[:, 1] < (np.floor(pts[:, 0] / crop.row_spacing) + 0.5) * crop.row_spacing * tb
    else:
        in_crop = pts[:, 1] < 0.0
    if not in_crop.any():
        return math.inf
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    px = pts[in_crop, 0]
    d_center = np.abs(px - np.round(px / crop.row_spacing) * crop.row_spacing)
    return float(max(0.0, (free_half - d_center).min()))


def min_distance_to_rows(x: float, params: EpisodeParams) -> float:
    """Lateral distance to the nearest vine-row edge (>=0).

    Only meaningful in the crop zone; in the headland it returns inf.
    Useful for the 'minimum distance to rows' metric.
    """
    crop = params.crop
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    d_center = nearest_alley_distance(x, crop.row_spacing)
    return max(0.0, free_half - d_center)


def feasibility_margin(params: EpisodeParams) -> float:
    """Geometric feasibility margin (dimensionless, v0).

    Compares the headland width with the minimum turning diameter
    needed for a lateral offset of `n_lanes * spacing`.
    Simple rule: ~2*R_min is needed for a tight U-turn into the adjacent
    lane; for n lanes, the lateral requirement is n*spacing.

    margin = H / (2 * R_min + n_lanes * spacing * 0.0) ... simple version:
    margin = H / (2*R_min). < 1 suggests a borderline/impossible manoeuvre
    in a single arc (it would need reversing or more space).

    It is only an indicator for the 'feasibility edge' regime; rigorous
    feasibility detection (Dubins) comes with the classical baseline
    (phase 6).
    """
    r_min = params.vehicle.r_min
    if r_min <= 0:
        return 0.0
    return params.crop.headland_width / (2.0 * r_min)


def is_likely_infeasible(params: EpisodeParams) -> bool:
    """v0 heuristic: narrow headland + large radius + long jump."""
    r_min = params.vehicle.r_min
    lateral = params.crop.n_lanes * params.crop.row_spacing
    # If the minimum diameter clearly exceeds the space + offset
    return params.crop.headland_width < (r_min * 1.2) and lateral > r_min
