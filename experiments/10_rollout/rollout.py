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
Sirve como techo: nivel 0 = modelo exacto. `modelo` cambia solo el simulador interno (las politicas siguen
recibiendo lo que diga `oraculo`): 'alumno' (estimado), 'real' (vehiculo real) o 'real_un' (vehiculo real y su
dinamica no modelada). Asi se separa que parte del techo viene de imaginar con el vehiculo correcto.
Con modelo='filtro', el vehiculo del simulador lo identifica mientras conduce un filtro de particulas
(identificador.py): se imagina con el mas probable y, con hipotesis=M, tambien con M muestras del posterior.
Con recup=1, cuando lo mejor seria parar se imaginan tambien maniobras de recuperacion: una orden fija
(velocidad y volante) durante unos pasos y despues una de las `recup_k` politicas mejor puntuadas.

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

VEH_FILAS = ("L", "delta_max", "tau_v", "tau_delta")  # vehiculo propio de cada hipotesis (filtro)
# maniobras de recuperacion: (velocidad, volante) normalizados, constantes durante T pasos
MANIOBRAS = [(v, d, T) for v in (-1.0, 1.0) for d in (-1.0, 0.0, 1.0) for T in (10, 20, 30)]
CONJUNTOS = {"todas": MANIOBRAS,  # 18: adelante o atras, volante a un lado, recto o al otro, 1, 2 o 3 s
             "atras": [m for m in MANIOBRAS if m[0] < 0],  # 9: solo marcha atras
             "atras23": [m for m in MANIOBRAS if m[0] < 0 and m[2] >= 20]}  # 6: marcha atras de 2 o 3 s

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
                 histeresis: float = 0.05, ruido_base: str = "propia", hipotesis: int = 0, nivel_hip: float = 0.5,
                 filtro: int = 0, modelo: str | None = None, mu_pol: str = "alumno", particulas: int = 512,
                 recup: int = 0, recup_k: int = 8, recup_cada: int = 1, maniobras: str = "todas"):
        """oraculo: 0 = vehiculo estimado por el alumno; 1 = vehiculo real; 2 = vehiculo real y tambien su
        dinamica no modelada (modelo interno exacto). ruido_base: politica que se perturba ('propia' o la
        'actual'). hipotesis: ademas del vehiculo nominal, M vehiculos con dinamica no modelada muestreada (nivel
        `nivel_hip`, el del entrenamiento) en cada episodio; cada candidata se puntua con la media. filtro=k: con
        hipotesis, solo las k mejores con el vehiculo nominal (mas la actual y parar) se imaginan con las demas;
        asi caben reservas grandes en el tiempo de una decision. modelo: vehiculo del simulador interno
        ('alumno', 'real', 'real_un' o 'filtro'); por defecto, el que corresponde a `oraculo` (0, 1 y 2).
        mu_pol: lo que reciben las politicas como vehiculo, la estimacion del alumno o la media del filtro.
        recup: maniobras de recuperacion (del conjunto `maniobras` de CONJUNTOS, cada una seguida de las recup_k
        politicas mejor puntuadas) cuando lo elegido seria parar; como mucho una vez cada `recup_cada` decisiones
        mientras siga parado."""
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
        self.filtro = int(filtro)
        self.modelo = modelo or ("alumno", "real", "real_un")[self.oraculo]
        assert self.modelo in ("alumno", "real", "real_un", "filtro")
        assert mu_pol in ("alumno", "filtro") and (mu_pol == "alumno" or self.modelo == "filtro")
        self.mu_pol = mu_pol
        self.recup, self.recup_k, self.recup_cada = int(recup), int(recup_k), max(int(recup_cada), 1)
        self.maniobras = CONJUNTOS[maniobras]
        self.pf = None
        if self.modelo == "filtro":
            from identificador import FiltroVehiculo

            b = self.base
            self.pf = FiltroVehiculo(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=particulas)
        self.extra: dict = {}  # columnas de episodes.csv (evaluate_regimes.run_episode)

    # ------------------------------------------------------------------ estimacion y modelo interno
    def _mu(self, obs: np.ndarray) -> np.ndarray:
        """Parametros normalizados que reciben las politicas: los reales (oraculo) o la estimacion del alumno
        con la geometria del mapa."""
        obs = np.asarray(obs, np.float32)
        if self.oraculo:
            return obs[BASE_DIM:BASE_DIM + PRIV_DIM].copy()
        mu = self.f.estimate(obs[None])[0].astype(np.float32)
        self.mu_alumno = mu.copy()
        if self.mu_pol == "filtro":
            mu[3:7] = self.pf.media_vehiculo()
        return mu

    def _params(self, mu: np.ndarray) -> EpisodeParams:
        """Modelo interno: el mapa real y el vehiculo real (modelo 'real' o 'real_un') o el estimado."""
        b = self.base
        crop = CropParams(**vars(b.params.crop))
        if self.modelo != "alumno":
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
        self.rec_sel = None  # maniobra de recuperacion en curso: (v, volante, pasos, politica despues)
        self.t_rec = 0
        self.n_recup = self.pasos_recup = 0
        self.ultima_recup = -10 ** 9  # decision en la que se imaginaron recuperaciones por ultima vez
        self.enviadas: list = []  # ultimas acciones enviadas (alimentan el retardo en las hipotesis)
        self.previo = None  # (estado, marcha, accion) del paso anterior, para el filtro
        self.mu_alumno = None
        if self.pf is not None:
            self.pf.rng = np.random.default_rng(semilla + 1)
            self.pf.reset()
        # hipotesis de dinamica no modelada del episodio: la nominal y M muestreadas del nivel de entrenamiento
        # (con el filtro se renuevan en cada decision)
        self.hip = None
        if self.modelo == "real_un":
            self.hip = [b.unmodeled.as_dict()]
        elif self.hipotesis > 0 and self.pf is None:
            self.hip = [UnmodeledDynamics().as_dict()] + [sample_unmodeled(self.rng, self.nivel_hip).as_dict()
                                                         for _ in range(self.hipotesis)]
        self._extra()

    def _extra(self) -> None:
        b = self.base
        n = b._steps + 1  # pasos decididos hasta ahora, este incluido
        self.extra = {"planes": self.n_planes, "cambios": self.n_cambios,
                      "frac_otra": self.pasos_otra / n, "frac_parado": self.pasos_parado / n,
                      "ms_plan": 1000 * self.t_plan_s / max(self.n_planes, 1), "pred_exito_0": self.pred_exito_0}
        if self.recup:
            self.extra["recups"] = self.n_recup
            self.extra["frac_recup"] = self.pasos_recup / n
        if self.pf is not None:  # error de la estimacion del vehiculo (unidades del rango de entrenamiento)
            v, un, pf = b.params.vehicle, b.unmodeled, self.pf
            real = (np.array([v.L, v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
            efectiva = real.copy()  # el filtro estima la batalla efectiva L / (1 - subviraje)
            efectiva[0] = (v.L / (1.0 - un.understeer) - pf.lo[0]) / pf.w[0]
            alumno = getattr(self, "mu_alumno", None)
            self.extra["err_filtro"] = float(np.abs(pf.media_vehiculo() - efectiva).mean())
            self.extra["err_alumno"] = float(np.abs(alumno[3:7] - real).mean()) if alumno is not None else np.nan

    def _candidatas(self) -> list[tuple[str, int]]:
        c = [("pol", j) for j in range(len(self.ppo))]
        c += [("ruido", r) for r in range(self.ruido)]
        if self.choice[0] in ("ruido", "cont") and self.ruido_sel is not None:
            c.append(("cont", 0))  # lo que queda de la perturbacion elegida antes
        if self.choice[0] == "recc":
            c.append(("recc", 0))  # lo que queda de la maniobra de recuperacion en curso
        if self.parar:
            c.append(("parar", 0))
        return c

    def _simular(self, mu: np.ndarray, cands: list, idx: np.ndarray, pert: np.ndarray, hips: list | None,
                 H: int, forz: np.ndarray | None = None, dur: np.ndarray | None = None,
                 devolver_sim: bool = False) -> tuple:
        """Imagina las candidatas (politica `idx`, perturbacion `pert` (K, H, 2)) con cada hipotesis de dinamica no
        modelada (None = solo el vehiculo nominal). `forz` (K, 2) y `dur` (K,): orden fija durante los primeros
        `dur` pasos (maniobras de recuperacion). Devuelve la puntuacion (K, nh) y si acaban en exito (K, nh), y
        con devolver_sim tambien el simulador al final (para pruebas).
        Puntuacion: exito (2 + holgura) > tiempo agotado o sin terminar (0,5-1) > choque (0-0,5)."""
        b = self.base
        sim = SimLote(self._params(mu), b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        K = len(cands)
        nh = len(hips) if hips else 1  # filas del lote: candidata c, hipotesis h -> c * nh + h
        if hips:
            def fila(c):
                return np.tile([float(h[c]) for h in hips], K)

            un = {c: fila(c) for c in hips[0] if c not in VEH_FILAS + ("holgura",)}
            veh = {c: fila(c) for c in VEH_FILAS} if VEH_FILAS[0] in hips[0] else None
            hol = fila("holgura") if "holgura" in hips[0] else (b._bl_delta if self.modelo == "real_un" else None)
            sim.cargar(K * nh, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, un=un,
                       ordenes=np.array(self.enviadas[-3:]) if self.enviadas else None, holgura=hol, veh=veh)
        else:
            sim.cargar(K, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches)
        idx, pert = np.repeat(idx, nh), np.repeat(pert, nh, axis=0)
        act = self.actores
        W = (act.W1[idx], act.b1[idx], act.W2[idx], act.b2[idx], act.W3[idx], act.b3[idx])
        o = np.empty((K * nh, BASE_DIM + PRIV_DIM))  # observacion de las politicas: la del simulador y mu
        o[:, BASE_DIM:] = mu.astype(np.float64)
        stop = np.repeat(np.array([t == "parar" for t, _ in cands]), nh)
        hay_stop = bool(stop.any())
        hay_forz = dur is not None and bool(np.any(dur > 0))
        if hay_forz:
            forz, dur = np.repeat(forz, nh, axis=0), np.repeat(dur, nh)
        for k in range(H):
            sim.obs(out=o)
            h = np.tanh(np.einsum("ki,kij->kj", o, W[0]) + W[1])
            h = np.tanh(np.einsum("ki,kij->kj", h, W[2]) + W[3])
            a = np.minimum(np.maximum(np.einsum("ki,kij->kj", h, W[4]) + W[5] + pert[:, k], -1.0), 1.0)
            if hay_stop:
                a[stop, 0] = 0.0
                a[stop, 1] = np.minimum(np.maximum(sim.d[stop] / D_ABS, -1.0), 1.0)
            if hay_forz:
                m = k < dur
                a[m] = forz[m]
            sim.paso(a)
            if (sim.fin != VIVO).all():
                break
        ex, ch = sim.fin == EXITO, sim.fin == CHOQUE
        s = 1.0 - 0.5 * np.minimum(sim.dpos(), 20.0) / 20.0
        s = np.where(ex, 2.0 + np.minimum(sim.margen, 0.3), s)
        s = np.where(ch, 0.5 * sim.n / H, s)
        if devolver_sim:
            return s.reshape(K, nh), ex.reshape(K, nh), sim
        return s.reshape(K, nh), ex.reshape(K, nh)

    def _puntuar(self, mu: np.ndarray, cands: list, idx: np.ndarray, pert: np.ndarray, forz: np.ndarray,
                 dur: np.ndarray, H: int, cur: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nota final (K,), nota con el primer vehiculo (K,) y exito previsto con el primer vehiculo (K,)."""
        if self.filtro > 0 and self.hip and len(self.hip) > 1 and self.modelo != "real_un":
            # dos pasos: todas con el vehiculo nominal (self.hip[0]; con el filtro, el mas probable); las `filtro`
            # mejores, la actual y parar, tambien con las demas hipotesis. Solo esas son elegibles; su nota es la
            # media de todas
            s0, ex = self._simular(mu, cands, idx, pert, self.hip[:1] if self.pf is not None else None, H, forz, dur)
            s0 = s0[:, 0]
            lista = set(np.argsort(-s0, kind="stable")[:self.filtro].tolist())
            lista |= {i for i, c in enumerate(cands) if c[0] == "parar"} | ({cur} if cur is not None else set())
            lista = sorted(lista)
            s1, _ = self._simular(mu, [cands[i] for i in lista], idx[lista], pert[lista], self.hip[1:], H,
                                  forz[lista], dur[lista])
            s = np.full(len(cands), -np.inf)
            s[lista] = (s0[lista] + s1.sum(axis=1)) / len(self.hip)
            return s, s0, ex[:, 0]
        S, ex = self._simular(mu, cands, idx, pert, self.hip, H, forz, dur)
        return S.mean(axis=1), S[:, 0], ex[:, 0]

    def _planificar(self, obs: np.ndarray) -> None:
        t0 = time.perf_counter()
        b = self.base
        if self.pf is not None:  # identificar con lo visto y renovar los vehiculos que se imaginan
            self.pf.rejuvenecer()
            self.hip = self.pf.hipotesis(1 + self.hipotesis)
        if self.choice[0] == "recc" and b._steps - self.t_rec >= self.rec_sel[2]:
            self.choice = ("pol", self.rec_sel[3])  # la maniobra ya termino: sigue su politica
        mu = self._mu(obs)
        cands = self._candidatas()
        K = len(cands)
        H = max(min(self.horizonte, b.max_steps - b._steps), 1)
        # perturbaciones: ruido gaussiano constante por bloques de 5 pasos, solo durante la ventana
        pert = np.zeros((K, H, 2))
        forz, dur = np.zeros((K, 2)), np.zeros(K, int)
        nuevos = {}
        base_ruido = self._politica_actual() if self.ruido_base == "actual" else 0
        pol_de = {}  # politica a la que se suma cada perturbacion (o que sigue a la maniobra)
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
            elif t == "recc":
                v, d, T, j = self.rec_sel
                forz[i], dur[i], pol_de[i] = (v, d), T - (b._steps - self.t_rec), j
        idx = np.array([j if t == "pol" else pol_de.get(i, 0) for i, (t, j) in enumerate(cands)])
        cur = self._indice(cands, self.choice)
        s, s0, ex0 = self._puntuar(mu, cands, idx, pert, forz, dur, H, cur)
        if self.n_planes == 0:
            self.pred_exito_0 = int(ex0[0])
        best = int(np.argmax(s))
        sel = cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best
        if (self.recup and cands[sel][0] == "parar"
                and self.n_planes - self.ultima_recup >= self.recup_cada):
            # lo mejor seria parar: imaginar maniobras de recuperacion seguidas de las politicas mejor puntuadas
            self.ultima_recup = self.n_planes
            pols = [i for i, c in enumerate(cands) if c[0] == "pol"]
            top = sorted(pols, key=lambda i: -s0[i])[:self.recup_k]
            rc = [("rec", (m, cands[i][1])) for m in range(len(self.maniobras)) for i in top]
            fr = np.array([self.maniobras[m][:2] for m, _ in (c[1] for c in rc)])
            dr = np.array([self.maniobras[m][2] for m, _ in (c[1] for c in rc)])
            ir = np.array([j for _, j in (c[1] for c in rc)])
            sr, _, _ = self._puntuar(mu, rc, ir, np.zeros((len(rc), H, 2)), fr, dr, H, None)
            cands = cands + rc
            s = np.concatenate([s, sr])
            best = int(np.argmax(s))
            sel = cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best
        nueva = cands[sel]
        if nueva[0] in ("ruido", "cont"):
            self.ruido_sel, self.t_plan, self.ruido_pol = nuevos[sel], b._steps, pol_de[sel]
            nueva = ("cont", 0)
        elif nueva[0] == "rec":
            m, j = nueva[1]
            self.rec_sel, self.t_rec = (*self.maniobras[m], j), b._steps
            self.n_recup += 1
            nueva = ("recc", 0)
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
        if t == "recc":
            return self.rec_sel[3]
        return j if t == "pol" else (self.ruido_pol if t == "cont" else 0)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        if self.pf is not None and self.previo is not None:
            t0 = time.perf_counter()
            self.pf.observar(*self.previo, b._state.copy())
            self.t_plan_s += time.perf_counter() - t0
        if b._steps % self.cada == 0:
            self._planificar(obs)
        t, j = self.choice
        if t == "parar":
            self.pasos_parado += 1
            a = np.array([0.0, np.clip(b._state[4] / D_ABS, -1, 1)], np.float32)
        elif t == "recc" and b._steps - self.t_rec < self.rec_sel[2]:
            self.pasos_recup += 1
            a = np.array(self.rec_sel[:2], np.float32)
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
        if self.pf is not None:
            self.previo = (b._state.copy(), int(b._gear), self.enviadas[-1])
        self._extra()
        return a


def make_policy(env, spec: str) -> RolloutPolicy:
    """spec = '<alumno .pt>[:maestros=propio|todos|0,3,5][:cada=n][:oraculo=0|1|2][:parar=0|1][:ruido=n]
    [:sigma=x][:ventana=n][:horizonte=n][:histeresis=x][:ruido_base=propia|actual][:hipotesis=M][:nivel_hip=x]
    [:filtro=k][:modelo=alumno|real|real_un|filtro][:mu_pol=alumno|filtro][:particulas=n][:recup=0|1]
    [:recup_k=n][:recup_cada=n][:maniobras=todas|atras|atras23]'."""
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return RolloutPolicy(env, parts[0], cuales=kw.get("maestros", "propio"), cada=int(kw.get("cada", 5)),
                         oraculo=int(kw.get("oraculo", "0")), parar=kw.get("parar", "1") == "1",
                         ruido=int(kw.get("ruido", 0)), sigma=float(kw.get("sigma", 0.3)),
                         ventana=int(kw.get("ventana", 20)), horizonte=int(kw.get("horizonte", 300)),
                         histeresis=float(kw.get("histeresis", 0.05)), ruido_base=kw.get("ruido_base", "propia"),
                         hipotesis=int(kw.get("hipotesis", 0)), nivel_hip=float(kw.get("nivel_hip", 0.5)),
                         filtro=int(kw.get("filtro", 0)), modelo=kw.get("modelo"), mu_pol=kw.get("mu_pol", "alumno"),
                         particulas=int(kw.get("particulas", 512)), recup=int(kw.get("recup", 0)),
                         recup_k=int(kw.get("recup_k", 8)), recup_cada=int(kw.get("recup_cada", 1)),
                         maniobras=kw.get("maniobras", "todas"))
