"""Safety shield with the latent world model.

At each step the policy (F_pert) proposes a; the model imagines `h` steps holding a. If the maximum
risk exceeds `risk`, alternatives are tried (a with noise, stop, full lock in both directions
forwards and backwards) and the one with the lowest risk + lam * |a' - a| is chosen.

It is evaluated like any other policy (obs of the F_pert environment):
  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml \
      --model "shield:runs/F_pert/seed_0/student_best.pt:runs/world/model.pt:risk=0.5"
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from model import load  # noqa: E402

FIXED_ALTERNATIVES = np.array([[0.0, 0.0], [0.5, 1.0], [0.5, -1.0], [-0.5, 1.0], [-0.5, -1.0],
                               [0.5, 0.0], [-0.5, 0.0]], np.float32)


class Shield:
    def __init__(self, env, policy, model, risk_value: float = 0.5, h: int = 10, n_alt: int = 16,
                 lam: float = 0.05, seed: int = 0):
        self.env, self.policy, self.model = env, policy, model
        self.risk_value, self.h, self.n_alt, self.lam = risk_value, h, n_alt, lam
        self.rng = np.random.default_rng(seed)
        self.interventions = 0  # steps with an intervention in the current episode
        self.trigger = ""

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.env.unwrapped._steps == 0:
            self.interventions, self.trigger = 0, ""
        a = np.asarray(self.policy(obs), dtype=np.float32)
        s0 = self.model.enc(torch.as_tensor(obs[None], dtype=torch.float32))
        candidates = np.concatenate([a[None], np.clip(a + self.rng.normal(0, 0.4, (self.n_alt, 2)), -1, 1),
                                FIXED_ALTERNATIVES]).astype(np.float32)
        seq = torch.as_tensor(np.repeat(candidates[:, None], self.h, axis=1))
        risk, _ = self.model.imagine(s0.expand(len(candidates), -1), seq)
        r = risk.max(1).values.numpy()
        if r[0] <= self.risk_value:
            return a
        self.interventions += 1
        self.trigger = str(self.interventions)  # stored in episodes.csv: intervened steps
        return candidates[int(np.argmin(r + self.lam * np.abs(candidates - a).sum(1)))]


def make_policy(env, spec: str) -> Shield:
    """spec = '<student .pt>:<model .pt>[:risk=x][:h=n][:lam=x]'."""
    from headland_rl.adaptation import load_student

    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[2:])
    return Shield(env, load_student(parts[0], True), load(parts[1]), risk_value=float(kw.get("risk", 0.5)),
                  h=int(kw.get("h", 10)), lam=float(kw.get("lam", 0.05)))
