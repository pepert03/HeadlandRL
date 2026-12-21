"""Stop alarm with the latent world model (experiments 02 and 04).

F_pert drives. At each step the model imagines `h` steps holding the proposed command; if the collision
risk exceeds `risk` for `patience` consecutive steps, the vehicle stops (speed 0, steering held)
and stays stopped until the end of the episode: the operator is alerted. Unlike the shield, no good
alternative command is needed.

The model's risk is biased upwards: in training, collisions (0.16 % of the steps) weigh
~630 times more. A risk r corresponds roughly to a true probability
sigmoid(logit(r) - 6.45): 0.99 -> ~14 %, 0.999 -> ~61 %, 0.9999 -> ~94 %. To avoid saturating in float32,
the signal is the maximum imagined logit (logit(r)), and the threshold is compared in logits.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --model "stop_alarm:runs/F_pert/seed_0/student_best.pt:runs/world/model.pt:risk=0.999:h=5:patience=1"
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from model import load  # noqa: E402

DELTA_ABS = math.radians(35.0)  # DEFAULT_DELTA_ABS_DEG: steering scale in NormalizedActions


class WorldModelMonitor:
    """Alarm signal: maximum collision logit when imagining `h` steps with the command held.

    Same interface as the monitors of experiment 02 (reset, update(obs, action))."""

    def __init__(self, model, h: int = 10):
        self.model = load(model) if isinstance(model, (str, Path)) else model
        self.h = int(h)

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def update(self, obs: np.ndarray, action: np.ndarray) -> float:
        s = self.model.enc(torch.as_tensor(np.asarray(obs, np.float32)[None]))
        a = torch.as_tensor(np.asarray(action, np.float32)[None])
        best = -math.inf
        for _ in range(self.h):
            s = self.model.step(s, a)
            best = max(best, float(self.model.collision(s)))
        return best


class StopAlarm:
    def __init__(self, env, policy, model, risk: float = 0.999, h: int = 5, patience: int = 1):
        self.env, self.policy = env, policy
        self.monitor = WorldModelMonitor(model, h)
        self.thr = math.log(risk / (1.0 - risk))  # threshold in logits
        self.patience = int(patience)
        self.trigger = ""
        self._reset()

    def _reset(self) -> None:
        self.over, self.stopped, self.trigger = 0, False, ""
        self.monitor.reset()

    def _stop(self) -> np.ndarray:
        delta = float(self.env.unwrapped._state[4])
        return np.array([0.0, np.clip(delta / DELTA_ABS, -1, 1)], np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0:
            self._reset()
        if self.stopped:
            return self._stop()
        a = np.asarray(self.policy(obs), np.float32)
        self.over = self.over + 1 if self.monitor.update(obs, a) > self.thr else 0
        if self.over >= self.patience:
            self.stopped = True
            self.trigger = str(base._steps)  # step at which it stops (in episodes.csv)
            return self._stop()
        return a


def make_policy(env, spec: str) -> StopAlarm:
    """spec = '<student .pt>:<model .pt>[:risk=x][:h=n][:patience=k]'."""
    from headland_rl.adaptation import load_student

    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[2:])
    return StopAlarm(env, load_student(parts[0], True), parts[1], risk=float(kw.get("risk", 0.999)),
                     h=int(kw.get("h", 5)), patience=int(kw.get("patience", 1)))
