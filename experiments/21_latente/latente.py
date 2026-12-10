"""El modelo del mundo latente como politica de examen (scripts/evaluate_regimes.py --model latente:...).

  latente:runs/latente21/seed_0/modelo.pt            planifica en el latente (lat_plan)
  latente:runs/latente21/seed_0/modelo.pt:plan=0     su politica sola, sin planificar (lat_pi)
Opciones: muestras=N, iters=N, horizonte=N (del planificador; por defecto, las del entrenamiento).
  mu=real|filtro|centro (experimento 24): de donde salen los 4 parametros del vehiculo que recibe el modelo.
    real    los del simulador (por defecto, lo de siempre)
    filtro  los estima mientras conduce el filtro de particulas de la octava ronda (experiments/10_rollout/
            identificador.py); `sens=x` es el ruido de sensores que el filtro da por sabido, `particulas=n`
    centro  el centro del rango de entrenamiento (0,5): no sabe nada del vehiculo
  Los 3 parametros del vinedo siguen siendo los reales (en el vehiculo salen del mapa).
  Varios modelos separados por '+' (experimento 27): en cada decision cada modelo propone la orden de su
    politica y todos puntuan cada propuesta imaginando en su propio latente (Agente.valor_imaginado); se da
    la mejor. `im=N` decisiones imaginadas (0 = solo el valor aprendido); `elige=media|min` como se juntan
    las notas de los modelos (min = la del modelo mas pesimista). Sin simulador escrito a mano.
    `veto=u`: si en la primera decision la nota (media de los modelos) de la orden elegida queda por debajo
    de u, no se intenta la maniobra. `aborta=u`: si mas tarde cae por debajo de u, frena y se queda parado.
    Experimento 33 (regla.py): `persiste=k` abandona solo si la nota lleva k decisiones seguidas por debajo;
    `choque=m` para si al menos m modelos imaginan que la orden elegida acaba en choque (`choque_k=k` decisiones
    seguidas). `traza=1` guarda en el examen la nota y los choques imaginados de cada decision (tr_nota, tr_min,
    tr_choque), para probar otras reglas sin volver a conducir.
  Modelos con memoria (experimento 29, entrenados con --mem): no reciben los 4 parametros del vehiculo; ven lo
    que hizo el vehiculo en sus ultimas decisiones. No hace falta ninguna opcion: va en el propio modelo.
  Modelos con mapa (experimento 30, entrenados con --mapa): no reciben los 3 numeros del vinedo; ven un mapa local
    de ocupacion alrededor del vehiculo (headland_rl/envs/mapa.py). Tampoco hace falta ninguna opcion.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from regla import Regla
from tdmpc import TRAZA, Agente, traza


class PoliticaLatente:
    def __init__(self, env, ruta: str, plan: bool = True, **opc):
        self.base = env.unwrapped
        self.agentes = [Agente.cargar(r) for r in ruta.split("+")]
        self.agente = self.agentes[0]
        self.im, self.elige = int(opc.get("im", 3)), str(opc.get("elige", "media"))
        assert self.elige in ("media", "min"), self.elige
        self.regla = Regla(veto=float(opc["veto"]) if "veto" in opc else None,
                           aborta=float(opc["aborta"]) if "aborta" in opc else None,
                           persiste=int(opc.get("persiste", 1)), choque=int(opc.get("choque", 0)),
                           choque_k=int(opc.get("choque_k", 1)))
        self.traza = str(opc.get("traza", "0")) == "1"
        c = self.agente.cfg
        c.n_samples = int(opc.get("muestras", c.n_samples))
        c.iters = int(opc.get("iters", c.iters))
        c.horizon = int(opc.get("horizonte", c.horizon))
        self.plan = plan
        self.mu = str(opc.get("mu", "real"))
        assert self.mu in ("real", "filtro", "centro"), self.mu
        self.mem = self.agente.cfg.mem
        assert all(ag.cfg.mem == self.mem for ag in self.agentes), "todos los modelos, con la misma memoria"
        assert not (self.mem and self.mu == "filtro"), "un modelo con memoria no usa el filtro"
        self._hist, self._estados, self._marcha = None, [], 1
        self.mapa = self.agente.cfg.mapa
        assert all(ag.cfg.mapa == self.mapa for ag in self.agentes), "todos los modelos, con el mismo mapa"
        self._g = None
        self.pf, self.previo = None, None
        if self.mu == "filtro":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_rollout"))
            from identificador import FiltroVehiculo

            from headland_rl.envs.reservada import NOMINAL_SENSOR

            b, sens = self.base, float(opc.get("sens", 0))
            self.pf = FiltroVehiculo(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges,
                                     n=int(opc.get("particulas", 512)),
                                     ruido=NOMINAL_SENSOR.scaled(sens).as_tuple_si() if sens else None)
        self.extra: dict = {}
        self._t = 0.0
        self._n = 0
        self._a = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        t0 = b._steps == 0
        if self.pf is not None:
            if t0:
                self.pf.rng = np.random.default_rng(1235)
                self.pf.reset()
                self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max
                self._errs = []
            elif self.previo is not None:
                self.pf.observar(*self.previo, b.estado_medido())  # cada paso del simulador, como la octava
        if self.mem:
            if t0:
                self._hist, self._estados = np.zeros((self.mem, TRAZA), dtype=np.float32), []
                self._err_aux = []
            self._estados.append(b.estado_medido())
        if not t0 and b._steps % self.agente.cfg.repetir:
            if self.pf is not None:
                self.previo = (b.estado_medido(), int(b._gear), np.asarray(self._a, float))
            return self._a  # segunda tanda: la orden se mantiene `repetir` pasos del simulador
        if t0:
            # misma semilla en cada escenario: el examen no depende del orden ni del proceso
            torch.manual_seed(1234)
            self._t, self._n = 0.0, 0
        ini = time.perf_counter()
        if self.mem:
            if not t0:  # la decision anterior ya se ha visto entera: pasa a la memoria
                self._hist = np.roll(self._hist, -1, axis=0)
                self._hist[-1] = traza(self._estados, self._a, self._marcha)
            self._estados, self._marcha = [b.estado_medido()], int(b._gear)
        if self.mapa:  # lo que hay alrededor del vehiculo, donde esta de verdad (como al entrenar)
            from headland_rl.envs.mapa import mapa_local

            self._g = mapa_local(*b._state[:3], b.params.crop, n=self.mapa)
        if self.mu != "real":
            obs = np.array(obs, dtype=np.float32)
            if self.mu == "centro":
                obs[15:19] = 0.5
            else:
                if not t0:
                    self.pf.rejuvenecer()
                m = self.pf.media_vehiculo()
                obs[15:19] = np.clip(m, 0.0, 1.0)
                self._errs.append(self._error(m))
        if len(self.agentes) > 1:
            a = self._conjunto(obs, t0)
        else:
            a = (self.agente.planificar(obs, t0, explorar=False, hist=self._hist, mapa=self._g) if self.plan
                 else self.agente.politica(obs, hist=self._hist, mapa=self._g))
        self._t += time.perf_counter() - ini
        self._n += 1
        self._a = a
        self.extra = {"ms_decision": 1000.0 * self._t / self._n}
        if self.mem:
            # error de la salida auxiliar del primer modelo al leer el vehiculo de la memoria, en unidades del rango
            # (0-1), para comparar con err_filtro. Solo tiene sentido en los modelos entrenados con --aux
            real = np.asarray(obs, dtype=np.float32)[15:19]  # con mu=real, la observacion trae el vehiculo real
            self._err_aux.append(float(np.abs(self.agente.vehiculo_estimado(self._hist) - real).mean()))
            self.extra.update(err_mem=self._err_aux[-1], err_mem_medio=float(np.mean(self._err_aux)))
        if len(self.agentes) > 1:
            n, d = np.array(self._notas), np.array(self._elegido)
            # nota de la orden elegida (primera decision, minima y ultima), cuanto discrepan los modelos sobre
            # ella, cuantas veces cambia el modelo elegido y que parte de las decisiones lleva cada uno
            self.extra.update(v0=float(n[0, 0]), v_min=float(n[:, 0].min()), v_fin=float(n[-1, 0]),
                              v0_min=float(n[0, 1]), disc0=float(n[0, 2]), disc_medio=float(n[:, 2].mean()),
                              frac_cambio=float(np.mean(d[1:] != d[:-1])) if len(d) > 1 else 0.0,
                              vetado=int(self._parado == 1), abortado=int(self._parado == 2),
                              **{f"uso_{j}": float(np.mean(d == j)) for j in range(len(self.agentes))})
            if self.traza:  # una fila por decision, hasta que para (experimento 33)
                self.extra.update(n_dec=len(n), tr_nota=";".join(f"{x:.2f}" for x in n[:, 0]),
                                  tr_min=";".join(f"{x:.2f}" for x in n[:, 1]),
                                  tr_choque="".join(str(c) for c in self._choques))
        if self.pf is not None:
            self.previo = (b.estado_medido(), int(b._gear), np.asarray(a, float))
            # error medio absoluto de los 4 parametros, en unidades del rango de entrenamiento (0-1): el de la
            # ultima decision y la media del episodio. Como en la octava, la batalla se compara con la efectiva
            self.extra["err_filtro"] = float(self._errs[-1].mean())
            self.extra["err_filtro_medio"] = float(np.mean(self._errs))
            for k, e in zip(("L", "delta_max", "tau_v", "tau_delta"), self._errs[-1]):
                self.extra[f"err_{k}"] = float(e)
        return a

    @torch.no_grad()
    def _conjunto(self, obs: np.ndarray, t0: bool) -> np.ndarray:
        """La orden que eligen entre todos los modelos (ver la cabecera)."""
        if t0:
            self._notas, self._elegido, self._choques, self._parado = [], [], [], 0
            self.regla.reset()
        if self._parado:  # ya decidio no seguir: velocidad cero y el volante donde esta
            return self._quieto()
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
        h = None if not self.mem else torch.as_tensor(self._hist).view(1, self.mem, TRAZA)
        g = None if not self.mapa else torch.as_tensor(self._g).view(1, self.mapa, self.mapa)
        zs = [ag.codificar(o, h, mapa=g) for ag in self.agentes]
        cands = torch.cat([ag.actuar_pi(z, False)[0] for ag, z in zip(self.agentes, zs)])  # (n, 2)
        n = len(cands)
        V = torch.stack([ag.valor_imaginado(z.repeat(n, 1), cands, self.im)
                         for ag, z in zip(self.agentes, zs)]).nan_to_num(-1e3)  # (modelo, propuesta)
        nota = V.min(0).values if self.elige == "min" else V.mean(0)
        j = int(torch.argmax(nota))
        self._notas.append((float(V[:, j].mean()), float(V[:, j].min()), float(V[:, j].std())))
        self._elegido.append(j)
        n_ch = 0
        if self.traza or self.regla.choque:  # cuantos modelos imaginan que la orden elegida acaba en choque
            for ag, z in zip(self.agentes, zs):
                paso, r_fin = ag.final_imaginado(z, cands[j:j + 1], self.im)
                n_ch += int(paso[0] >= 0 and r_fin[0] < 0)
        self._choques.append(n_ch)
        self._parado = self.regla.decide(t0, self._notas[-1][0], n_ch)
        if self._parado:
            return self._quieto()
        return cands[j].numpy()

    def _quieto(self) -> np.ndarray:
        from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG

        d = float(self.base.estado_medido()[4]) / np.radians(DEFAULT_DELTA_ABS_DEG)
        return np.array([0.0, np.clip(d, -1.0, 1.0)], dtype=np.float32)

    def _error(self, m: np.ndarray) -> np.ndarray:
        v, un, pf = self.base.params.vehicle, self.base.unmodeled, self.pf
        real = (np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
        return np.abs(m - real)


def make_policy(env, spec: str) -> PoliticaLatente:
    partes = spec.split(":")
    opc = dict(p.split("=", 1) for p in partes[1:])
    plan = opc.pop("plan", "1") != "0"
    return PoliticaLatente(env, partes[0], plan, **opc)
