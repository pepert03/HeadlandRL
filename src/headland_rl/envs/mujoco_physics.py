"""Alternative physics for the same vehicle: MuJoCo instead of the bicycle model (experiment 20).

The usual environment moves the vehicle with a hand-written kinematic model, and the planner imagines with that
same model: by construction they almost coincide. Here the vehicle is a rigid body with four wheels that roll and
slip on the ground in an independent physics engine (MuJoCo): Ackermann steering on the two front wheels,
rear-wheel drive with limited torque, mass and inertia, finite grip and slope. None of this is in the planner's
internal model, nor was it used to train the policies.

What does NOT change: the map, collisions, the gear-change logic, the command delay and dead zone, and the
first-order response of the low-level loops (tau_v, tau_delta), which here is the set-point followed by the
servos. The state seen by the environment is the usual one: rear axle (x, y), heading, speed indicated by the
rear wheels and the equivalent bicycle steering angle.

Vehicle magnitudes (approximate, from the Renault Twizy 80 datasheet; there are no measurements of the CAR
vehicle): about 560 kg with sensors, 0.28 m wheel radius, 57 N m motor torque with 9.23 reduction (263 N m per
wheel).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WHEEL_RADIUS, WHEEL_WIDTH, BODY_MASS, WHEEL_MASS, WHEEL_TORQUE = 0.28, 0.07, 520.0, 10.0, 263.0
STEP = 0.002  # integration step [s]


@dataclass
class Terrain:
    mu: float = 1.0  # wheel-ground grip
    slope_deg: float = 0.0  # terrain slope
    dir_deg: float = 0.0  # downhill direction (0 = +x, 90 = +y)
    rolling_resistance: float = 0.0  # rolling resistance of each wheel [N m]

    def as_dict(self) -> dict:
        return {"mu": self.mu, "slope_deg": self.slope_deg, "dir_deg": self.dir_deg, "rolling_resistance": self.rolling_resistance}


TERRAIN_FAMILIES = ("field", "mud", "hillside")


def sample_terrain(rng: np.random.Generator, level: float, family: str = "field") -> Terrain:
    """level 0: firm, flat ground. level 1: field (grip 0.5-0.9, up to 6 degrees of slope). level 2: hard
    field (grip 0.3-0.6, 4-10 degrees). Values in between are interpolated.

    Experiment 34, terrains that no training has seen (level is not used; training draws the level
    between 0 and 2: grip 0.3-1.0 and up to 10 degrees):
      mud (mud)      grip 0.18-0.28 (lower than ever), almost flat (0-2 degrees)
      hillside (hillside) slope of 11-15 degrees (steeper than ever), with good grip (0.75-1.0)
    Both are drivable: with rear-wheel drive and half the weight at the back, the vehicle climbs as long as
    0.5 * grip exceeds the slope plus the rolling resistance, and here it does so with margin."""
    assert family in TERRAIN_FAMILIES, family
    if family != "field":
        mu, slope = ((rng.uniform(0.18, 0.28), rng.uniform(0.0, 2.0)) if family == "mud"
                   else (rng.uniform(0.75, 1.0), rng.uniform(11.0, 15.0)))
        return Terrain(mu=float(mu), slope_deg=float(slope), dir_deg=float(rng.uniform(0.0, 360.0)),
                       rolling_resistance=float(rng.uniform(0.0, 8.0)))
    n = max(float(level), 0.0)
    if n == 0.0:
        return Terrain()
    f = min(n, 2.0) - 1.0  # -1..1: from firm to hard, through field
    if f <= 0:
        mu = rng.uniform(1.0 - 0.5 * n, 1.0 - 0.1 * n)
        slope = rng.uniform(0.0, 6.0 * n)
    else:
        mu = rng.uniform(0.5 - 0.2 * f, 0.9 - 0.3 * f)
        slope = rng.uniform(4.0 * f, 6.0 + 4.0 * f)
    return Terrain(mu=float(mu), slope_deg=float(slope), dir_deg=float(rng.uniform(0.0, 360.0)),
                   rolling_resistance=float(rng.uniform(0.0, 8.0 * min(n, 2.0))))


def _xml(L: float, track: float, mu: float, rolling_resistance: float, scene: str = "", overhangs: tuple = (0.315, 0.315), width: float = 1.23) -> str:
    r, w = WHEEL_RADIUS, WHEEL_WIDTH
    wheel = (f'<geom type="cylinder" size="{r} {w}" euler="90 0 0" mass="{WHEEL_MASS}" '
             f'friction="{mu} 0.005 0.0001" condim="3" rgba="0.12 0.12 0.12 1"/>')
    # body shell: visual only (no collisions or mass; collisions with the vineyard are checked by the environment)
    lx = 0.5 * (overhangs[0] + L + overhangs[1])
    box = (f'<geom type="box" size="{lx} {0.5 * width - 0.09} 0.2" pos="{lx - overhangs[1]} 0 0.25" contype="0" '
            f'conaffinity="0" rgba="0.2 0.45 0.85 1"/>'
            f'<geom type="box" size="{0.45 * lx} {0.5 * width - 0.2} 0.28" pos="{0.8 * lx - overhangs[1]} 0 0.72" contype="0" '
            f'conaffinity="0" rgba="0.75 0.85 0.95 0.7"/>')
    turn = f'damping="0.5" frictionloss="{rolling_resistance}" armature="0.3"'
    return f"""
<mujoco model="vehicle">
  <option timestep="{STEP}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/><global offwidth="1280" offheight="800"/></visual>
  <worldbody>
    <geom name="ground_colour" type="plane" size="0 0 1" friction="{mu} 0.005 0.0001" condim="3" rgba="0.62 0.52 0.38 1"/>
    {scene}
    <body name="chassis" pos="0 0 {r}">
      <freejoint name="is_clear"/>
      <inertial pos="{0.45 * L} 0 0.25" mass="{BODY_MASS}" diaginertia="120 300 350"/>
      {box}
      <body name="tl" pos="0 {track / 2} 0"><joint name="tl_giro" type="hinge" axis="0 1 0" {turn}/>{wheel}</body>
      <body name="tr" pos="0 {-track / 2} 0"><joint name="tr_giro" type="hinge" axis="0 1 0" {turn}/>{wheel}</body>
      <body name="dl_dir" pos="{L} {track / 2} 0">
        <joint name="dl_dir" type="hinge" axis="0 0 1" range="-60 60" limited="true" damping="40" armature="2"/>
        <inertial pos="0 0 0" mass="3" diaginertia="0.1 0.1 0.1"/>
        <body name="dl"><joint name="dl_giro" type="hinge" axis="0 1 0" {turn}/>{wheel}</body>
      </body>
      <body name="dr_dir" pos="{L} {-track / 2} 0">
        <joint name="dr_dir" type="hinge" axis="0 0 1" range="-60 60" limited="true" damping="40" armature="2"/>
        <inertial pos="0 0 0" mass="3" diaginertia="0.1 0.1 0.1"/>
        <body name="dr"><joint name="dr_giro" type="hinge" axis="0 1 0" {turn}/>{wheel}</body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="dir_l" joint="dl_dir" kp="6000" forcerange="-800 800"/>
    <position name="dir_r" joint="dr_dir" kp="6000" forcerange="-800 800"/>
    <velocity name="mot_l" joint="tl_giro" kv="8000" forcerange="{-WHEEL_TORQUE} {WHEEL_TORQUE}"/>
    <velocity name="mot_r" joint="tr_giro" kv="8000" forcerange="{-WHEEL_TORQUE} {WHEEL_TORQUE}"/>
  </actuator>
</mujoco>"""


class MuJoCoPhysics:
    """The vehicle of one episode in MuJoCo. `move` advances one environment step (dt) and returns the state."""

    def __init__(self, vehicle, terrain: Terrain, dt: float, scene: str = "", held_out=None):
        import mujoco

        self.mj = mujoco
        # experiment 34: held-out actuator dynamics (envs/held_out.py) on top of this physics. Misaligned
        # wheels (what is measured is the steering wheel, not the wheels), steering actuator with a maximum rate
        # and actual advance different from what the wheels indicate. The reduced steering limit is applied by the
        # environment. Drift and heading jolts are not applied: here the terrain provides them
        r = held_out if held_out is not None and held_out.active() else None
        self.steer_off = math.radians(r.steer_offset_deg) if r else 0.0
        self.speed_scale = 1.0 + (r.speed_gain if r else 0.0)
        self.steer_step_limit = math.radians(r.steer_rate_deg_s) * STEP if r and r.steer_rate_deg_s > 0 else 0.0
        self.L, self.track = float(vehicle.L), float(vehicle.width) - 2 * WHEEL_WIDTH
        self.terrain, self.dt = terrain, float(dt)
        self.n_sub = max(int(round(dt / STEP)), 1)
        self.m = mujoco.MjModel.from_xml_string(_xml(self.L, self.track, terrain.mu, terrain.rolling_resistance, scene,
                                                       (vehicle.front_overhang, vehicle.rear_overhang),
                                                       float(vehicle.width)))
        self.d = mujoco.MjData(self.m)
        a, b = math.radians(terrain.slope_deg), math.radians(terrain.dir_deg)
        self.m.opt.gravity[:] = 9.81 * np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), -math.cos(a)])
        j = lambda n: self.m.joint(n)  # noqa: E731
        self.steer_qpos = [int(j(n).qposadr[0]) for n in ("dl_dir", "dr_dir")]
        self.wheel_dofs = [int(j(n).dofadr[0]) for n in ("tl_giro", "tr_giro")]
        self.ref_v = self.ref_d = 0.0

    # ------------------------------------------------------------------ steering geometry
    def _ackermann(self, delta: float) -> tuple[float, float]:
        """Left and right wheel angles for a bicycle angle delta."""
        t = math.tan(delta)
        return math.atan(self.L * t / (self.L - 0.5 * self.track * t)), math.atan(self.L * t / (self.L + 0.5 * self.track * t))

    def _delta(self) -> float:
        """Bicycle angle equivalent to the two front wheels (mean of the cotangents)."""
        tl, tr = (math.tan(float(self.d.qpos[q])) for q in self.steer_qpos)
        if abs(tl) < 1e-9 or abs(tr) < 1e-9:
            return 0.5 * (math.atan(tl) + math.atan(tr))
        if tl * tr < 0:
            return 0.0
        return math.atan(2.0 * tl * tr / (tl + tr))

    # ------------------------------------------------------------------ state
    def reset(self, state: np.ndarray) -> None:
        """Places the vehicle at (x, y, heading, v, delta) and settles it on the ground."""
        mj = self.mj
        x, y, th, v, delta = (float(s) for s in state)
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = (x, y, WHEEL_RADIUS)
        self.d.qpos[3:7] = (math.cos(th / 2), 0.0, 0.0, math.sin(th / 2))
        dl, dr = self._ackermann(delta + self.steer_off)
        self.d.qpos[self.steer_qpos[0]], self.d.qpos[self.steer_qpos[1]] = dl, dr
        self.d.qvel[:2] = (v * self.speed_scale * math.cos(th), v * self.speed_scale * math.sin(th))
        for k in self.wheel_dofs:
            self.d.qvel[k] = v * self.speed_scale / WHEEL_RADIUS
        self.ref_v, self.ref_d = v, delta
        self.d.ctrl[:] = (dl, dr, v * self.speed_scale / WHEEL_RADIUS, v * self.speed_scale / WHEEL_RADIUS)
        mj.mj_forward(self.m, self.d)

    def state(self) -> np.ndarray:
        q = self.d.qpos
        th = math.atan2(2.0 * (q[3] * q[6] + q[4] * q[5]), 1.0 - 2.0 * (q[5] ** 2 + q[6] ** 2))
        v = WHEEL_RADIUS * 0.5 * (float(self.d.qvel[self.wheel_dofs[0]]) + float(self.d.qvel[self.wheel_dofs[1]])) / self.speed_scale
        return np.array([float(q[0]), float(q[1]), th, v, self._delta() - self.steer_off])

    def true_speed(self) -> float:
        """Chassis speed along its axis (how fast it actually moves, not what the wheels indicate)."""
        th = self.state()[2]
        return float(self.d.qvel[0]) * math.cos(th) + float(self.d.qvel[1]) * math.sin(th)

    def move(self, v_target: float, delta_cmd: float, tau_v: float, tau_delta: float) -> np.ndarray:
        """One environment step: the low-level loops move the set-point towards the command with their time
        constants and the servos follow it; the physics does the rest."""
        mj = self.mj
        av = 1.0 - math.exp(-STEP / max(tau_v, 1e-6))
        ad = 1.0 - math.exp(-STEP / max(tau_delta, 1e-6))
        for _ in range(self.n_sub):
            self.ref_v += (v_target - self.ref_v) * av
            step_d = (delta_cmd - self.ref_d) * ad
            if self.steer_step_limit > 0:
                step_d = min(max(step_d, -self.steer_step_limit), self.steer_step_limit)
            self.ref_d += step_d
            dl, dr = self._ackermann(self.ref_d + self.steer_off)
            k = math.tan(self._delta()) / self.L  # current curvature: each rear wheel at its own speed
            w = self.ref_v * self.speed_scale / WHEEL_RADIUS
            self.d.ctrl[:] = (dl, dr, w * (1.0 - 0.5 * self.track * k), w * (1.0 + 0.5 * self.track * k))
            mj.mj_step(self.m, self.d)
        return self.state()
