"""Experiment 37: bulb-turn guide path (forward only) when it is faster than the one with reversing.

Hybrid A* returns the cheapest path in equivalent metres (reversing and direction changes have a fixed cost),
which is almost never a bulb turn even when the headland allows one. Here both options are planned and the one
that is quicker to drive is chosen, counting what each direction change costs: braking, waiting for the gear
change (gear_switch_time) and pulling away again.
"""
from __future__ import annotations

import numpy as np

from ..envs.params import EpisodeParams, VehicleParams
from .hybrid_astar import count_segments, plan

# braking and pulling away at each direction change, on top of the stopped gear-change time [s].
# Measured in the final evaluation (experiment 36): fitting the time of completed manoeuvres to their length and
# number of changes, each direction change costs about 3 s (2.9-3.1 s with TurnWM and with round eight, in MuJoCo
# and in our own simulator, R2 0.88-0.94); 1 s is the gear change and the rest is braking and pulling away
T_BRAKE_RESTART = 2.0


def estimated_drive_time(poses: np.ndarray, v: VehicleParams) -> float:
    """Time to drive the path [s]: each metre at the maximum speed for its direction and each direction change
    with its stop."""
    if len(poses) < 2:
        return 0.0
    step = np.diff(poses[:, :2], axis=0)
    d = np.hypot(step[:, 0], step[:, 1])
    forward = step[:, 0] * np.cos(poses[:-1, 2]) + step[:, 1] * np.sin(poses[:-1, 2]) >= 0
    t = d[forward].sum() / v.v_max + d[~forward].sum() / v.v_rev_max
    return float(t + (count_segments(poses) - 1) * (v.gear_switch_time + T_BRAKE_RESTART))


def plan_with_bulb(p: EpisodeParams, start: np.ndarray, max_exp: int, max_segments: int,
                      criterion: str = "rapida"):
    """Like `plan`, but if the path includes reversing it also tries a forward-only one (bulb turn).
    criterion "rapida": keep whichever is quicker to drive; "always": keep the bulb turn whenever it exists
    (experiment 37, second version: with this vehicle the bulb turn is almost never faster).
    Returns (poses or None, expansions, info)."""
    poses, n = plan(p, start=start, max_exp=max_exp, max_segments=max_segments)
    info: dict = {"bulb": False}
    if poses is None or count_segments(poses) == 1:
        return poses, n, info
    info["t_reverse"] = round(estimated_drive_time(poses, p.vehicle), 1)
    forward_poses, n1 = plan(p, start=start, max_exp=max_exp, max_segments=1)
    if forward_poses is not None:
        info["t_bulb"] = round(estimated_drive_time(forward_poses, p.vehicle), 1)
        if criterion == "always" or info["t_bulb"] < info["t_reverse"]:
            info["bulb"] = True
            return forward_poses, n + n1, info
    return poses, n + n1, info
