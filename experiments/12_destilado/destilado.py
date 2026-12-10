"""Politica destilada del planificador (experimento 12): una sola red, sin imaginar nada.

En cada paso: el filtro de particulas identifica el vehiculo con lo visto (como en el experimento 10) y la red
decide con [observacion base, geometria del mapa, vehiculo identificado]. No hay reserva de politicas ni
simulaciones: lo unico que se calcula ademas de la red es el filtro.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --model "destilado:runs/destilado/piloto/iter_2/best_model.zip" --outdir runs/destilado/piloto/iter_2/nivel_0.5

spec = '<red .zip>[:mu=filtro|alumno|real][:student=<alumno F_pert .pt>][:sens=x][:cada=n][:particulas=n]'
  mu=filtro  vehiculo identificado por el filtro (por defecto; es con lo que se entreno la red)
  mu=alumno  vehiculo que estima el alumno F_pert (mas barato, menos preciso)
  mu=real    vehiculo real (oraculo, para medir cuanto cuesta la identificacion)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "10_rollout"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from headland_rl.adaptation import BASE_DIM, PRIV_DIM  # noqa: E402


class DestiladoPolicy:
    def __init__(self, env, red: str, mu: str = "filtro", student: str | None = None, sens: float = 0.0,
                 cada: int = 5, particulas: int = 512):
        from stable_baselines3 import PPO

        assert mu in ("filtro", "alumno", "real")
        self.env, self.base = env, env.unwrapped
        self.mem = None
        if red.endswith(".pt"):  # red con memoria: usa tambien el historial que trae la observacion
            import memoria

            self.mem = memoria.cargar(red)
            self._hist = lambda o: memoria.historial_de_obs(o, self.mem.hist)
        else:
            self.net = PPO.load(red, device="cpu")
        self.mu, self.cada = mu, int(cada)
        self.pf = self.f = None
        if mu == "filtro":
            from identificador import FiltroVehiculo

            from headland_rl.envs.reservada import NOMINAL_SENSOR

            b = self.base
            self.pf = FiltroVehiculo(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=particulas,
                                     ruido=NOMINAL_SENSOR.scaled(float(sens)).as_tuple_si() if sens else None)
        elif mu == "alumno":
            from headland_rl.adaptation import load_student

            self.f = load_student(student or "runs/F_pert/seed_0/student_best.pt", True)
        self.extra: dict = {}

    def _reset(self) -> None:
        b = self.base
        self.previo = None
        self.t_s, self.n = 0.0, 0
        if self.pf is not None:  # misma semilla que el planificador del experimento 10
            semilla = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
            self.pf.rng = np.random.default_rng(semilla + 1)
            self.pf.reset()
            self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        t0 = time.perf_counter()
        obs = np.asarray(obs, np.float32)
        mu = obs[BASE_DIM:BASE_DIM + PRIV_DIM].copy()  # geometria del mapa (y, con mu=real, el vehiculo real)
        if self.pf is not None:
            if self.previo is not None:
                self.pf.observar(*self.previo, b.estado_medido())
            if b._steps % self.cada == 0:
                self.pf.rejuvenecer()
            mu[3:7] = self.pf.media_vehiculo()
        elif self.f is not None:
            mu = self.f.estimate(obs[None])[0].astype(np.float32)
        x = np.concatenate([obs[:BASE_DIM], mu])
        if self.mem is not None:
            a = self.mem.actuar(x, self._hist(obs))
        else:
            a = self.net.predict(x[None], deterministic=True)[0][0]
        if self.pf is not None:
            self.previo = (b.estado_medido(), int(b._gear), np.clip(np.asarray(a, np.float64), -1.0, 1.0))
        self.t_s += time.perf_counter() - t0
        self.n += 1
        self.extra = {"ms_paso": 1000 * self.t_s / self.n}
        return a


def make_policy(env, spec: str) -> DestiladoPolicy:
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return DestiladoPolicy(env, parts[0], mu=kw.get("mu", "filtro"), student=kw.get("student"),
                           sens=float(kw.get("sens", 0)), cada=int(kw.get("cada", 5)),
                           particulas=int(kw.get("particulas", 512)))
