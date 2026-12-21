"""UNMODELLED dynamics: perturbations that oracle E never sees.

They measure what happens when the real vehicle departs from the bicycle
model with first-order lags (experiments 01, 02 and 06). No parameter enters
the privileged vector or the randomisation ranges: a policy can only adapt to
them from how the vehicle responds.

With every field at zero the simulator is exactly the usual one.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class UnmodeledDynamics:
    slope_bias_mps: float = 0.0  # slope towards +y: subtracts up to this from the uphill speed
    slip_long: float = 0.0  # slip: the vehicle advances (1 - slip) times what the wheels indicate
    understeer: float = 0.0  # understeer: turns (1 - understeer) times what the bicycle model says
    backlash_deg: float = 0.0  # steering backlash: dead band of +-backlash at the wheels
    lag_speed_gain: float = 0.0  # steering responds more slowly at speed: tau_delta * (1 + g * |v|/v_max)
    deadband_mps: float = 0.0  # throttle dead zone: a smaller |v_cmd| does not move the vehicle
    delay_steps: int = 0  # command delay, in simulation steps

    def active(self) -> bool:
        return any(getattr(self, f.name) != 0 for f in fields(self))

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# values at level 1.0 (level 0.5 = half, etc.)
MAX_UNMODELED = UnmodeledDynamics(
    slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
    lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3,
)
NAMES = [f.name for f in fields(UnmodeledDynamics)]


def sample_unmodeled(rng: np.random.Generator, level: float, p_active: float = 0.5) -> UnmodeledDynamics:
    """Each perturbation is switched on with probability p_active (at least one)
    with magnitude uniform in [0, level * maximum]."""
    level = float(np.clip(level, 0.0, 1.0))
    if level == 0.0:
        return UnmodeledDynamics()
    on = rng.random(len(NAMES)) < p_active
    if not on.any():
        on[rng.integers(len(NAMES))] = True
    out = {}
    for name, a in zip(NAMES, on):
        top = getattr(MAX_UNMODELED, name) * level
        if not a:
            out[name] = 0
        elif name == "delay_steps":
            out[name] = int(rng.integers(1, int(round(top)) + 1)) if top >= 1 else 0
        else:
            out[name] = float(rng.uniform(0.0, top))
    return UnmodeledDynamics(**out)
