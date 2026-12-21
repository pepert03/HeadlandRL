"""Environment parameters: vehicle, crop and domain-randomisation ranges.

Default ranges taken from the report (revised proposal + "Model, parameters, etc."):
  - row spacing:            1.8 - 3.2 m
  - headland width:         3 - 10 m
  - target lane:            1 - 4 lanes away
  - L (wheelbase):          1.4 - 2.0 m (real Twizy: 1.69 m)
  - delta_max:              20 - 35 deg (real Twizy: ~26 deg)
  - tau_v:                  0.1 - 0.5 s
  - tau_delta:              0.2 - 0.8 s

v_max, row widths, initial noise and tolerances are NOT in the report:
they are v0 implementation decisions, marked as such. v_max and the footprint
come from the Twizy paper (Bengochea-Guevara et al., Smart Agric. Tech. 2025).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math


@dataclass
class VehicleParams:
    """Vehicle parameters (bicycle model + first-order actuation)."""

    L: float = 1.69  # wheelbase [m], real Twizy
    delta_max_deg: float = 26.0  # max. steering angle [deg], real Twizy ~26
    tau_v: float = 0.3  # speed time constant [s] (full closed loop)
    tau_delta: float = 0.5  # steering time constant [s] (full closed loop)
    v_max: float = 0.83  # maximum linear speed [m/s]: 3 km/h, the Twizy's
    # operating limit in the vineyard (Bengochea-Guevara et al. 2025)
    v_rev_max: float = 0.5  # maximum reverse speed [m/s] (v0 decision; needed:
    # the nominal Twizy+H=6 does not allow forward-only Dubins, metric 11 of the report)
    gear_switch_time: float = 1.0  # [s] stopped to switch forward/reverse
    # (v0 decision: the gear is changed over CAN by emulating the buttons; to be measured)
    # Footprint (rectangle) relative to the rear axle, the reference point of the
    # bicycle model. Twizy: 2.32 x 1.19 m (1.23 m chassis with field wheels);
    # length = rear_overhang + L + front_overhang. Overhangs split equally
    # (v0 decision, to be measured).
    width: float = 1.23  # [m]
    front_overhang: float = 0.315  # [m] front axle -> bumper
    rear_overhang: float = 0.315  # [m] rear axle -> bumper

    @property
    def delta_max(self) -> float:
        return math.radians(self.delta_max_deg)

    @property
    def r_min(self) -> float:
        """Minimum turning radius R_min = L / tan(delta_max)."""
        return self.L / math.tan(self.delta_max)


@dataclass
class CropParams:
    """Geometric parameters of the crop / manoeuvre."""

    row_spacing: float = 2.5  # row spacing [m]
    headland_width: float = 6.0  # headland width [m]
    n_lanes: int = 1  # lanes between start and target (1-4)
    row_width: float = 0.5  # thickness of the vine row [m] (v0 decision)
    crop_depth: float = 5.0  # simulated crop depth along -y [m] (v0)
    x_margin: float = 2.0  # valid lateral margin outside the rows [m] (v0)
    y_margin_top: float = 1.0  # valid rear margin beyond the headland [m] (v0)
    # OBLIQUE row end (17 Nov 2026): angle [degrees] of the line where the rows end, relative to the
    # perpendicular to them. 0 = all rows end at the same height (the usual case). With angle > 0 the
    # rows end progressively further forward towards the target side (its lane starts further away than the
    # start lane); with angle < 0, further back. The headland is the strip parallel to that line, and
    # `headland_width` is measured perpendicular to it. See geometry.py.
    end_angle_deg: float = 0.0
    # WEDGE-shaped headland (experiment 30): angle [degrees] of the outer headland edge relative to the
    # perpendicular to the rows. None = parallel to the row end (the usual case). Otherwise the edge rotates
    # about its mid-manoeuvre point (x = n_lanes * row_spacing / 2), where the headland is still
    # `headland_width` wide: wider on one side and narrower on the other. Only in derived evaluation sets.
    # See geometry.py.
    edge_angle_deg: float | None = None


@dataclass
class InitNoise:
    """Initial-pose noise (only used when the geometry is randomised)."""

    x_std: float = 0.15  # [m] (v0 decision)
    y_std: float = 0.15  # [m] (v0 decision)
    theta_std_deg: float = 5.0  # [deg] (v0 decision)


@dataclass
class DomainRanges:
    """Uniform sampling ranges for DR (training, in distribution)."""

    row_spacing: tuple[float, float] = (1.8, 3.2)
    headland_width: tuple[float, float] = (3.0, 10.0)
    n_lanes: tuple[int, int] = (1, 4)
    L: tuple[float, float] = (1.4, 2.0)
    delta_max_deg: tuple[float, float] = (20.0, 35.0)
    tau_v: tuple[float, float] = (0.1, 0.5)
    tau_delta: tuple[float, float] = (0.2, 0.8)
    # Oblique row end [degrees] (CropParams.end_angle_deg). (0, 0) = always perpendicular, the usual case.
    # Not part of the privileged vector: the angle can be inferred from the target position, which is already
    # in the observation (x + dx_goal, y + dy_goal).
    end_angle_deg: tuple[float, float] = (0.0, 0.0)


@dataclass
class EpisodeParams:
    """Concrete parameters of one episode (already sampled)."""

    vehicle: VehicleParams = field(default_factory=VehicleParams)
    crop: CropParams = field(default_factory=CropParams)

    def as_privileged_vector(self) -> list[float]:
        """Vector mu of true parameters (condition E / oracle)."""
        return [
            self.crop.row_spacing,
            self.crop.headland_width,
            float(self.crop.n_lanes),
            self.vehicle.L,
            self.vehicle.delta_max_deg,
            self.vehicle.tau_v,
            self.vehicle.tau_delta,
        ]

    @staticmethod
    def privileged_names() -> list[str]:
        return [
            "row_spacing",
            "headland_width",
            "n_lanes",
            "L",
            "delta_max_deg",
            "tau_v",
            "tau_delta",
        ]
