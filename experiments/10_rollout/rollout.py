"""Rollout: F_pert imagina antes de actuar (experimento 10).

Cada `cada` pasos, el simulador interno parte del estado actual del vehiculo e imagina hasta el final de
la maniobra (o `horizonte` pasos) que pasaria con cada candidata. El simulador usa el mapa del vinedo y el
vehiculo que estima el alumno, sin dinamica no modelada. Las candidatas son:
  - las politicas E_pert de la reserva, la propia primero, cada una con la estimacion del alumno;
  - (ruido=N) la propia con N perturbaciones de la orden durante `ventana` pasos;
  - (parar=1) frenar y quedarse parado.
Se conduce con la mejor hasta la siguiente decision. Orden de preferencia: exito > tiempo agotado > choque.
Entre exitos gana la de mas holgura a los limites; entre tiempos agotados, la que acaba mas cerca; entre
choques, la que choca mas tarde. Se mantiene la actual si no es peor que la mejor en mas de `histeresis`.
Es el rollout con varias politicas base de Bertsekas: con un modelo exacto nunca es peor que la mejor de
ellas sola (propiedad de mejora del coste).

Con oraculo=1, el simulador usa el vehiculo real y las politicas reciben los parametros reales (E_pert).
Sirve como techo: nivel 0 = modelo exacto.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0 --workers 16 \
      --model "rollout:runs/F_pert/seed_0/student_best.pt:maestros=todos:cada=5" --outdir runs/rollout/todos/seed_0/nivel_0
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from simulador import CHOQUE, D_ABS, EXITO, VIVO, Actores, SimLote  # noqa: E402

from headland_rl.adaptation import BASE_DIM, PRIV_DIM, load_student  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled  # noqa: E402


def maestros(student_path: str, cuales: str) -> list[str]:
    """Rutas de las politicas de la reserva, la del alumno primero: 'propio', 'todos' o '0,3,5' (semillas del
    oraculo del alumno), seguido opcionalmente de '+<condicion>' para anadir sus 10 semillas
    (p. ej. 'todos+E_pert_arma+E_pert_largo'; misma observacion y misma red que E_pert)."""
    own = torch.load(student_path, map_location="cpu", weights_only=False)["meta"]["teacher"]
    partes = cuales.split("+")
    if partes[0] == "propio":
        seeds = []
    else:
        seeds = range(10) if partes[0] == "todos" else [int(k) for k in partes[0].split(",")]
    otros = [re.sub(r"seed_\d+", f"seed_{k}", own) for k in seeds]
    out = [own] + [p for p in otros if p != own]
    for cond in partes[1:]:
        out += [re.sub(r"runs/[^/]+/seed_\d+", f"runs/{cond}/seed_{k}", own) for k in range(10)]
    return out


class RolloutPolicy:
    def __init__(self, env, student_path: str, cuales: str = "propio", cada: int = 5, oraculo: int = 0,
                 parar: bool = True, ruido: int = 0, sigma: float = 0.3, ventana: int = 20, horizonte: int = 300,
                 histeresis: float = 0.05, ruido_base: str = "propia", hipotesis: int = 0, nivel_hip: float = 0.5):
        """oraculo: 0 = vehiculo estimado por el alumno; 1 = vehiculo real; 2 = vehiculo real y tambien su
        dinamica no modelada (modelo interno exacto). ruido_base: politica que se perturba ('propia' o la
        'actual'). hipotesis: ademas del vehiculo nominal, M vehiculos con dinamica no modelada muestreada (nivel
        `nivel_hip`, el del entrenamiento) en cada episodio; cada candidata se puntua con la media."""
        from stable_baselines3 import PPO

        self.env, self.base = env, env.unwrapped
        self.f = load_student(student_path, True)
        paths = maestros(student_path, cuales)
        self.ppo = [self.f.teacher] + [PPO.load(p, device="cpu") for p in paths[1:]]
        self.actores = Actores(self.ppo)
        self.cada, self.oraculo, self.parar = int(cada), int(oraculo), bool(parar)
        self.ruido, self.sigma, self.ventana = int(ruido), float(sigma), int(ventana)
        self.horizonte, self.histeresis = int(horizonte), float(histeresis)
        assert ruido_base in ("propia", "actual")
        self.ruido_base, self.hipotesis, self.nivel_hip = ruido_base, int(hipotesis), float(nivel_hip)
        self.extra: dict = {}  # columnas de episodes.csv (evaluate_regimes.run_episode)

    # ------------------------------------------------------------------ estimacion y modelo interno
    def _mu(self, obs: np.ndarray) -> np.ndarray:
        """Parametros normalizados que reciben las politicas: los reales (oraculo) o la estimacion del alumno
        con la geometria del mapa."""
        obs = np.asarray(obs, np.float32)
        if self.oraculo:
            return obs[BASE_DIM:BASE_DIM + PRIV_DIM].copy()
        return self.f.estimate(obs[None])[0].astype(np.float32)

    def _params(self, mu: np.ndarray) -> EpisodeParams:
        """Modelo interno: el mapa real y el vehiculo real (oraculo) o el estimado."""
        b = self.base
        crop = CropParams(**vars(b.params.crop))
        if self.oraculo:
            return EpisodeParams(vehicle=b.params.vehicle, crop=crop)
        r, fv = b.ranges, b.fixed_vehicle
        den = [lo + float(m) * (hi - lo) for (lo, hi), m in
               zip([r.L, r.delta_max_deg, r.tau_v, r.tau_delta], mu[3:7])]
        veh = VehicleParams(**{**vars(fv), "L": den[0], "delta_max_deg": den[1], "tau_v": den[2], "tau_delta": den[3]})
        return EpisodeParams(vehicle=veh, crop=crop)

    # ------------------------------------------------------------------ episodio
    def _reset(self) -> None:
        b = self.base
        semilla = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
        self.rng = np.random.default_rng(semilla)
        self.choice = ("pol", 0)
        self.ruido_sel: np.ndarray | None = None
        self.ruido_pol = 0  # politica a la que se suma la perturbacion elegida
        self.t_plan = 0
        self.n_planes = self.n_cambios = 0
        self.pasos_otra = self.pasos_parado = 0
        self.t_plan_s = 0.0
        self.pred_exito_0 = -1  # lo que preveia el primer plan para la propia (1 exito, 0 no)
        self.enviadas: list = []  # ultimas acciones enviadas (alimentan el retardo en las hipotesis)
        # hipotesis de dinamica no modelada del episodio: la nominal y M muestreadas del nivel de entrenamiento
        self.hip = None
        if self.oraculo == 2:
            self.hip = [b.unmodeled.as_dict()]
        elif self.hipotesis > 0:
            self.hip = [UnmodeledDynamics().as_dict()] + [sample_unmodeled(self.rng, self.nivel_hip).as_dict()
                                                         for _ in range(self.hipotesis)]
        self._extra()

    def _extra(self) -> None:
        b = self.base
        n = b._steps + 1  # pasos decididos hasta ahora, este incluido
        self.extra = {"planes": self.n_planes, "cambios": self.n_cambios,
                      "frac_otra": self.pasos_otra / n, "frac_parado": self.pasos_parado / n,
                      "ms_plan": 1000 * self.t_plan_s / max(self.n_planes, 1), "pred_exito_0": self.pred_exito_0}

    def _candidatas(self) -> list[tuple[str, int]]:
        c = [("pol", j) for j in range(len(self.ppo))]
        c += [("ruido", r) for r in range(self.ruido)]
        if self.choice[0] in ("ruido", "cont") and self.ruido_sel is not None:
            c.append(("cont", 0))  # lo que queda de la perturbacion elegida antes
        if self.parar:
            c.append(("parar", 0))
        return c

    def _planificar(self, obs: np.ndarray) -> None:
        t0 = time.perf_counter()
        b = self.base
        mu = self._mu(obs)
        sim = SimLote(self._params(mu), b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        cands = self._candidatas()
        K = len(cands)
        nh = len(self.hip) if self.hip else 1  # filas del lote: candidata c, hipotesis h -> c * nh + h
        if self.hip:
            un = {c: np.tile([float(h[c]) for h in self.hip], K) for c in self.hip[0]}
            sim.cargar(K * nh, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, un=un,
                       ordenes=np.array(self.enviadas[-3:]) if self.enviadas else None,
                       holgura=b._bl_delta if self.oraculo == 2 else None)
        else:
            sim.cargar(K, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches)
        H = max(min(self.horizonte, b.max_steps - b._steps), 1)
        # perturbaciones: ruido gaussiano constante por bloques de 5 pasos, solo durante la ventana
        pert = np.zeros((K, H, 2))
        nuevos = {}
        base_ruido = self._politica_actual() if self.ruido_base == "actual" else 0
        pol_de = {}  # politica a la que se suma cada perturbacion
        for i, (t, _) in enumerate(cands):
            if t == "ruido":
                blo = self.rng.normal(0.0, self.sigma, ((self.ventana + 4) // 5, 2))
                nuevos[i] = np.repeat(blo, 5, axis=0)[:self.ventana]
                pert[i, :min(self.ventana, H)] = nuevos[i][:H]
                pol_de[i] = base_ruido
            elif t == "cont":
                resto = self.ruido_sel[b._steps - self.t_plan:]
                nuevos[i] = resto
                pert[i, :min(len(resto), H)] = resto[:H]
                pol_de[i] = self.ruido_pol
        idx = np.array([j if t == "pol" else pol_de.get(i, 0) for i, (t, j) in enumerate(cands)])
        idx, pert = np.repeat(idx, nh), np.repeat(pert, nh, axis=0)
        act = self.actores
        W = (act.W1[idx], act.b1[idx], act.W2[idx], act.b2[idx], act.W3[idx], act.b3[idx])
        mu_in = np.tile(mu.astype(np.float64), (K * nh, 1))
        stop = np.repeat(np.array([t == "parar" for t, _ in cands]), nh)
        for k in range(H):
            o = np.concatenate([sim.obs(), mu_in], axis=1)
            h = np.tanh(np.einsum("ki,kij->kj", o, W[0]) + W[1])
            h = np.tanh(np.einsum("ki,kij->kj", h, W[2]) + W[3])
            a = np.clip(np.einsum("ki,kij->kj", h, W[4]) + W[5] + pert[:, k], -1.0, 1.0)
            if stop.any():
                a[stop, 0] = 0.0
                a[stop, 1] = np.clip(sim.d[stop] / D_ABS, -1.0, 1.0)
            sim.paso(a)
            if (sim.fin != VIVO).all():
                break
        # puntuacion: exito (2 + holgura) > tiempo agotado o sin terminar (0,5-1) > choque (0-0,5); con
        # hipotesis, la media de cada candidata
        ex, ch = sim.fin == EXITO, sim.fin == CHOQUE
        s = 1.0 - 0.5 * np.minimum(sim.dpos(), 20.0) / 20.0
        s = np.where(ex, 2.0 + np.minimum(sim.margen, 0.3), s)
        s = np.where(ch, 0.5 * sim.n / H, s)
        s = s.reshape(K, nh).mean(axis=1)
        best = int(np.argmax(s))
        cur = self._indice(cands, self.choice)
        sel = cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best
        if self.n_planes == 0:
            self.pred_exito_0 = int(ex[0])
        nueva = cands[sel]
        if nueva[0] in ("ruido", "cont"):
            self.ruido_sel, self.t_plan, self.ruido_pol = nuevos[sel], b._steps, pol_de[sel]
            nueva = ("cont", 0)
        if nueva != self.choice:
            self.n_cambios += 1
        self.choice = nueva
        self.n_planes += 1
        self.t_plan_s += time.perf_counter() - t0

    @staticmethod
    def _indice(cands, choice) -> int | None:
        for i, c in enumerate(cands):
            if c == choice:
                return i
        return None

    def _politica_actual(self) -> int:
        t, j = self.choice
        return j if t == "pol" else (self.ruido_pol if t == "cont" else 0)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        if b._steps % self.cada == 0:
            self._planificar(obs)
        t, j = self.choice
        if t == "parar":
            self.pasos_parado += 1
            a = np.array([0.0, np.clip(b._state[4] / D_ABS, -1, 1)], np.float32)
        else:
            mu = self._mu(obs)
            o = np.concatenate([np.asarray(obs, np.float32)[:BASE_DIM], mu])[None]
            a = self.ppo[self._politica_actual()].predict(o, deterministic=True)[0][0]
            if t == "cont":
                k = b._steps - self.t_plan
                if k < len(self.ruido_sel):
                    a = np.clip(a + self.ruido_sel[k], -1.0, 1.0).astype(np.float32)
            if not (t == "pol" and j == 0):
                self.pasos_otra += 1
        self.enviadas = (self.enviadas + [np.clip(np.asarray(a, np.float64), -1.0, 1.0)])[-3:]
        self._extra()
        return a


def make_policy(env, spec: str) -> RolloutPolicy:
    """spec = '<alumno .pt>[:maestros=propio|todos|0,3,5][:cada=n][:oraculo=0|1|2][:parar=0|1][:ruido=n]
    [:sigma=x][:ventana=n][:horizonte=n][:histeresis=x][:ruido_base=propia|actual][:hipotesis=M][:nivel_hip=x]'."""
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return RolloutPolicy(env, parts[0], cuales=kw.get("maestros", "propio"), cada=int(kw.get("cada", 5)),
                         oraculo=int(kw.get("oraculo", "0")), parar=kw.get("parar", "1") == "1",
                         ruido=int(kw.get("ruido", 0)), sigma=float(kw.get("sigma", 0.3)),
                         ventana=int(kw.get("ventana", 20)), horizonte=int(kw.get("horizonte", 300)),
                         histeresis=float(kw.get("histeresis", 0.05)), ruido_base=kw.get("ruido_base", "propia"),
                         hipotesis=int(kw.get("hipotesis", 0)), nivel_hip=float(kw.get("nivel_hip", 0.5)))
