"""Environment wrappers for training with SB3."""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .headland_env import DEFAULT_DELTA_ABS_DEG


class NormalizedActions(gym.ActionWrapper):
    """Policy actions in [-1, 1]^2 -> physical commands for the environment.

    v:     a0 >= 0 -> a0 * v_max ; a0 < 0 -> a0 * v_rev_max (0 still means stop)
    delta: a1 * 35 deg (the environment clips it to the episode's delta_max)
    The base environment still accepts physical units (classical controllers).
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        veh = env.unwrapped.fixed_vehicle
        self.v_max, self.v_rev = veh.v_max, veh.v_rev_max
        self.d_abs = math.radians(DEFAULT_DELTA_ABS_DEG)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def action(self, action: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        v = a[0] * (self.v_max if a[0] >= 0 else self.v_rev)
        return np.array([v, a[1] * self.d_abs])
