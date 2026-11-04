"""A-RMA y recompensa por sondear: reajuste de la politica de E con PPO viendo
la estimacion del alumno congelado en lugar de los parametros reales.

El entorno de F (obs base + mu real + historial) se envuelve en EstimatedMu:
  observacion -> [obs base, mu_hat]   (19 dims, la misma forma que ve E)
  recompensa  += bonus * (error_{t-1} - error_t)   (error medio de la dinamica)
La mu real solo se usa para la geometria (mapa) y para el bonus.

  uv run python experiments/03_identificacion_activa/entrenar_sondeo.py \
      --student runs/F/seed_0/student_best.pt --bonus 20 --steps 2000000 --out runs/F_sondeo/seed_0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gymnasium import spaces  # noqa: E402

from comun import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import BASE_DIM, GEOM, PRIV_DIM, load_student, save_student  # noqa: E402


class EstimatedMu(gym.Wrapper):
    """Sustituye la mu real por la estimacion del alumno y anade el bonus de sondeo."""

    def __init__(self, env: gym.Env, student_path: str, bonus: float):
        super().__init__(env)
        torch.set_num_threads(1)
        self.pol = load_student(student_path)
        self.bonus = bonus
        lo = env.observation_space.low[: BASE_DIM + PRIV_DIM]
        hi = env.observation_space.high[: BASE_DIM + PRIV_DIM]
        self.observation_space = spaces.Box(lo, hi, dtype=np.float32)
        self._err = None

    def _convert(self, obs):
        mu_hat = self.pol.estimate(obs)[0]
        mu = obs[BASE_DIM:BASE_DIM + PRIV_DIM]
        err = float(np.abs(mu_hat - mu)[GEOM.stop:].mean())
        return np.concatenate([obs[:BASE_DIM], mu_hat]).astype(np.float32), err

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        o, self._err = self._convert(obs)
        return o, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        o, err = self._convert(obs)
        if self.bonus:
            r += self.bonus * (self._err - err)
        info["mu_err"] = err
        self._err = err
        return o, r, term, trunc, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="configs/train_F.yaml")
    ap.add_argument("--bonus", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--lr", type=float, default=1e-4, help="menor que en E: es un reajuste")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv

    cfg = load_config(str(ROOT / args.config))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.student, map_location="cpu", weights_only=False)
    venv = SubprocVecEnv([lambda r=r: Monitor(EstimatedMu(build_env(cfg, args.seed + 3000 + r),
                                                          args.student, args.bonus))
                          for r in range(args.n_envs)])
    model = PPO.load(ck["meta"]["teacher"], env=venv, device="cpu",
                     custom_objects={"learning_rate": args.lr})
    model.set_random_seed(args.seed)
    model.tensorboard_log = str(out / "tb")
    model.learn(args.steps, reset_num_timesteps=False)
    model.save(out / "policy.zip")
    venv.close()
    # alumno con el nuevo profesor: se examina con scripts/evaluate_regimes.py
    student = load_student(args.student).student
    save_student(out / "student.pt", student,
                 {**ck["meta"], "teacher": str(out / "policy.zip"), "arma_bonus": args.bonus,
                  "arma_steps": args.steps})
    print(f"-> {out / 'student.pt'}")


if __name__ == "__main__":
    main()
