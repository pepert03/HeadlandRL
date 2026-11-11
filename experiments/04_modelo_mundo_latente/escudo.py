"""Escudo de seguridad con el modelo del mundo latente.

En cada paso la politica (F_pert) propone a; el modelo imagina `h` pasos manteniendo a. Si el riesgo
maximo supera `riesgo`, se prueban alternativas (a con ruido, parar, girar al tope en ambos sentidos
hacia delante y hacia atras) y se elige la de menor riesgo + lam * |a' - a|.

Se examina como cualquier politica (obs del entorno de F_pert):
  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml \
      --model "escudo:runs/F_pert/seed_0/student_best.pt:runs/mundo/modelo.pt:riesgo=0.5"
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from modelo import load  # noqa: E402

FIXED_ALTERNATIVES = np.array([[0.0, 0.0], [0.5, 1.0], [0.5, -1.0], [-0.5, 1.0], [-0.5, -1.0],
                               [0.5, 0.0], [-0.5, 0.0]], np.float32)


class Shield:
    def __init__(self, env, policy, model, riesgo: float = 0.5, h: int = 10, n_alt: int = 16,
                 lam: float = 0.05, seed: int = 0):
        self.env, self.policy, self.model = env, policy, model
        self.riesgo, self.h, self.n_alt, self.lam = riesgo, h, n_alt, lam
        self.rng = np.random.default_rng(seed)
        self.interventions = 0  # pasos con intervencion en el episodio en curso
        self.trigger = ""

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.env.unwrapped._steps == 0:
            self.interventions, self.trigger = 0, ""
        a = np.asarray(self.policy(obs), dtype=np.float32)
        s0 = self.model.enc(torch.as_tensor(obs[None], dtype=torch.float32))
        cands = np.concatenate([a[None], np.clip(a + self.rng.normal(0, 0.4, (self.n_alt, 2)), -1, 1),
                                FIXED_ALTERNATIVES]).astype(np.float32)
        seq = torch.as_tensor(np.repeat(cands[:, None], self.h, axis=1))
        risk, _ = self.model.imagine(s0.expand(len(cands), -1), seq)
        r = risk.max(1).values.numpy()
        if r[0] <= self.riesgo:
            return a
        self.interventions += 1
        self.trigger = str(self.interventions)  # se guarda en episodes.csv: pasos intervenidos
        return cands[int(np.argmin(r + self.lam * np.abs(cands - a).sum(1)))]


def make_policy(env, spec: str) -> Shield:
    """spec = '<alumno .pt>:<modelo .pt>[:riesgo=x][:h=n][:lam=x]'."""
    from headland_rl.adaptation import load_student

    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[2:])
    return Shield(env, load_student(parts[0], True), load(parts[1]), riesgo=float(kw.get("riesgo", 0.5)),
                  h=int(kw.get("h", 10)), lam=float(kw.get("lam", 0.05)))
