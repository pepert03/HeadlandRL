"""HELD-OUT dynamics and sensor noise: what only appears in the robustness evaluation.

`unmodeled.py` describes effects that training (level 0.5) and the experiment 10 particle filter
know about: the filter uses the same equations. Nobody knows about what is in this module: the
policies were not trained with it, and neither the internal simulator nor the filter models it. It
measures what happens when the real vehicle departs from the model in an unanticipated way.

Signed effects (steering offset, different steering limit on each side, drift direction) are given
in the WORLD frame. In a left-turn scenario (`mirror`) the environment simulates the mirrored world,
so those signs are flipped (`ReservedDynamics.mirrored`).

The maximum magnitudes are a provisional decision (there are no Twizy measurements): they are meant
to be plausible for a slow agricultural vehicle, not to represent a specific one.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np


@dataclass
class ReservedDynamics:
    steer_offset_deg: float = 0.0  # misaligned wheels: effective angle = steering + this (>0, to the left)
    steer_rate_deg_s: float = 0.0  # maximum slew rate of the steering actuator (0 = unlimited)
    steer_asym: float = 0.0  # steering limit reduced in one direction, as a fraction (>0 reduces the left side)
    speed_gain: float = 0.0  # the vehicle advances (1 + this) times what the wheels indicate
    drift_mps: float = 0.0  # downhill lateral drift at maximum speed [m/s]
    drift_dir_deg: float = 0.0  # drift direction in the plane (0 = +x, 90 = +y)
    yaw_noise_dps: float = 0.0  # rough terrain: random heading jolts [degrees/s, std. dev.]

    def active(self) -> bool:
        return any(getattr(self, f.name) != 0 for f in fields(self) if f.name != "drift_dir_deg")

    def as_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def mirrored(self) -> "ReservedDynamics":
        """The same vehicle seen in the mirror x -> -x (left turn)."""
        return replace(self, steer_offset_deg=-self.steer_offset_deg, steer_asym=-self.steer_asym,
                       drift_dir_deg=(180.0 - self.drift_dir_deg) % 360.0)


# values at level 1.0 (level 0.5 = half). The steering-rate limit works the other way round: 60 degrees/s
# is barely noticeable and 25 degrees/s is slow (the limit of 30 in the 9 November experiment already cost
# manoeuvres in the borderline cases).
MAX_RESERVED = ReservedDynamics(steer_offset_deg=2.0, steer_rate_deg_s=25.0, steer_asym=0.2, speed_gain=0.15,
                                drift_mps=0.05, yaw_noise_dps=2.0)
STEER_RATE_FREE = 60.0
RESERVED_NAMES = ["steer_offset_deg", "steer_rate_deg_s", "steer_asym", "speed_gain", "drift_mps",
                  "yaw_noise_dps"]


def sample_reserved(rng: np.random.Generator, level: float, p_active: float = 0.5) -> ReservedDynamics:
    """Like `sample_unmodeled`: each effect is switched on with probability p_active (at least one), with
    magnitude uniform up to level * maximum. Signed effects go to one side or the other at random."""
    level = max(float(level), 0.0)  # above 1 it extrapolates (breakdown curve)
    if level == 0.0:
        return ReservedDynamics()
    on = rng.random(len(RESERVED_NAMES)) < p_active
    if not on.any():
        on[rng.integers(len(RESERVED_NAMES))] = True
    out: dict = {}
    for name, a in zip(RESERVED_NAMES, on):
        if not a:
            continue
        top = getattr(MAX_RESERVED, name) * level
        if name == "steer_rate_deg_s":
            lo = max(STEER_RATE_FREE - (STEER_RATE_FREE - MAX_RESERVED.steer_rate_deg_s) * level, 15.0)
            out[name] = float(rng.uniform(lo, STEER_RATE_FREE))
        elif name in ("steer_offset_deg", "steer_asym"):
            out[name] = float(rng.uniform(-top, top))
        else:
            out[name] = float(rng.uniform(0.0, top))
    if "drift_mps" in out:
        out["drift_dir_deg"] = float(rng.uniform(0.0, 360.0))
    return ReservedDynamics(**out)


@dataclass
class SensorNoise:
    """Gaussian white noise on the vehicle's measurements (standard deviations per sample)."""

    pos_std: float = 0.0  # position [m]
    theta_std_deg: float = 0.0  # heading [degrees]
    v_std: float = 0.0  # speed [m/s]
    delta_std_deg: float = 0.0  # steering angle [degrees]

    def active(self) -> bool:
        return any(getattr(self, f.name) != 0 for f in fields(self))

    def scaled(self, k: float) -> "SensorNoise":
        return SensorNoise(**{f.name: getattr(self, f.name) * k for f in fields(self)})

    def as_tuple_si(self) -> tuple[float, float, float, float]:
        """(position [m], heading [rad], speed [m/s], steering [rad])."""
        return (self.pos_std, float(np.radians(self.theta_std_deg)), self.v_std,
                float(np.radians(self.delta_std_deg)))


# level 1.0 (provisional decision): dual-antenna RTK-GNSS in the field with some margin over the datasheet
# (the Twizy carries a Septentrio mosaic-H), standard wheel odometry and steering sensor
NOMINAL_SENSOR = SensorNoise(pos_std=0.02, theta_std_deg=0.3, v_std=0.02, delta_std_deg=0.3)


@dataclass
class GpsError:
    """Localisation errors that are NOT white noise (experiment 14, part C1).

    `SensorNoise` is independent at each sample. A real GNSS error lasts seconds (drift and multipath),
    jumps when the fixed solution is lost, and arrives late after passing through the localisation filter.
    Here: a Gauss-Markov position bias per axis, fixed-duration jumps and a pose delay (position and
    heading; speed and steering come from other sensors and are not delayed)."""

    bias_std: float = 0.0  # position bias: stationary standard deviation per axis [m]
    bias_tau: float = 20.0  # bias correlation time [s]
    jump_rate: float = 0.0  # jumps per second
    jump_std: float = 0.0  # size of each jump per axis [m]
    jump_dur: float = 3.0  # duration of a jump [s]
    delay_steps: int = 0  # delay of the measured pose [steps]

    def active(self) -> bool:
        return self.bias_std > 0 or (self.jump_rate > 0 and self.jump_std > 0) or self.delay_steps > 0

    def scaled(self, k: float) -> "GpsError":
        """Level k: bias and jumps k times larger and delay k times longer; time constants are unchanged."""
        return replace(self, bias_std=self.bias_std * k, jump_std=self.jump_std * k,
                       delay_steps=int(round(self.delay_steps * k)))


# level 1.0 (provisional decision, no Twizy measurements): 3 cm bias lasting about 20 s, a jump of about
# 10 cm for 3 s once a minute on average, and 0.1 s of pose delay
NOMINAL_GPS = GpsError(bias_std=0.03, bias_tau=20.0, jump_rate=1.0 / 60.0, jump_std=0.10, jump_dur=3.0, delay_steps=1)
