"""Escudo de seguridad con el modelo del mundo latente.

En cada paso: la politica propone a; el modelo imagina `horizon` pasos
manteniendo a. Si el riesgo maximo supera `risk`, se prueban `n_alt`
alternativas (a con ruido, frenar, girar al tope en ambos sentidos) y se
elige la de menor riesgo + lambda * |a' - a|.

  uv run python experiments/04_modelo_mundo_latente/escudo.py --policy runs/F/seed_0/student_best.pt \
      --model experiments/04_modelo_mundo_latente/modelo.pt --risk 0.3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from comun import ROOT, build_env, load_config, load_policy, run, scenarios, wilson  # noqa: E402
from modelo import load  # noqa: E402

FIXED_ALTERNATIVES = np.array([[0.0, 0.0], [0.3, 1.0], [0.3, -1.0], [-0.3, 1.0], [-0.3, -1.0]], np.float32)


class Shield:
    def __init__(self, policy, model, risk: float, horizon: int, n_alt: int, lam: float, seed: int = 0):
        self.policy, self.model = policy, model
        self.risk, self.horizon, self.n_alt, self.lam = risk, horizon, n_alt, lam
        self.rng = np.random.default_rng(seed)
        self.interventions = 0
        self.steps = 0

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        a = np.asarray(self.policy(obs), dtype=np.float32)
        self.steps += 1
        s0 = self.model.enc(torch.as_tensor(obs[None], dtype=torch.float32))
        cands = np.concatenate([a[None], np.clip(a + self.rng.normal(0, 0.4, (self.n_alt, 2)), -1, 1),
                                FIXED_ALTERNATIVES]).astype(np.float32)
        seq = torch.as_tensor(np.repeat(cands[:, None], self.horizon, axis=1))
        risk, _ = self.model.imagine(s0.expand(len(cands), -1), seq)
        r = risk.max(1).values.numpy()
        if r[0] <= self.risk:
            return a
        self.interventions += 1
        score = r + self.lam * np.abs(cands - a).sum(1)
        return cands[int(np.argmin(score))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--policy-config", default="configs/train_F.yaml",
                    help="el modelo del mundo necesita la obs del entorno de F")
    ap.add_argument("--model", required=True)
    ap.add_argument("--risk", type=float, default=0.3)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--n-alt", type=int, default=16)
    ap.add_argument("--lam", type=float, default=0.05)
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_geometry", "ood_dynamics", "ood_joint",
                                                     "feasibility_edge"])
    args = ap.parse_args()

    env = build_env(load_config(str(ROOT / args.policy_config)))
    policy = load_policy(args.policy)
    model = load(args.model)
    for name, pol in (("sin escudo", policy),
                      ("con escudo", Shield(policy, model, args.risk, args.horizon, args.n_alt, args.lam))):
        for reg in args.regimes:
            res = [run(env, pol, s) for s in scenarios([reg])]
            k = sum(r["success"] for r in res)
            c = np.mean([r["collided"] for r in res])
            lo, hi = wilson(k, len(res))
            print(f"{name:11s} {reg:17s} exito {k / len(res):.0%} [{lo:.0%}-{hi:.0%}] choques {c:.0%}", flush=True)
        if isinstance(pol, Shield):
            print(f"intervenciones: {pol.interventions / max(pol.steps, 1):.1%} de los pasos")


if __name__ == "__main__":
    main()
