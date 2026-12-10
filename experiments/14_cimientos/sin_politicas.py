"""Imaginar sin politicas aprendidas (experimento 14, parte B).

El planificador del experimento 10 con una reserva CLASICA en lugar de redes: las candidatas son el seguidor de
`experiments/07_benchmark/clasico.py` sobre varios planes de Hybrid A* y la opcion de parar. Todo lo demas es lo
del mejor modelo: el filtro de particulas identifica el vehiculo mientras conduce, cada candidata se imagina
hasta el final con el vehiculo mas probable y con M muestras del filtro, y se sigue la de mejor nota media.
Sirve para saber cuanto del resultado del experimento 10 se debe a las politicas aprendidas y cuanto a imaginar
con el vehiculo identificado.

Cada `cada` pasos:
  1. el filtro se pone al dia; el seguidor y Hybrid A* usan el vehiculo mas probable;
  2. se imaginan los planes vigentes (cada uno desde el punto del plan por el que va el vehiculo) y parar;
  3. si lo mejor es parar, el vehiculo esta parado y queda presupuesto, se REPLANIFICA desde donde esta con el
     vehiculo identificado (es el "retroceder y reintentar" del clasico: Hybrid A* decide si retrocede).
Planes en cada replanificacion: con holgura minima de 0, 0,10 y 0,20 m (hasta 5 tramos; si no hay camino con
una holgura no se prueba la siguiente) y uno solo hacia delante (giro en bombilla).

Nada esta ajustado con el examen: las ganancias del seguidor son las del 5 de noviembre (biblioteca de
entrenamiento) y lo demas copia al experimento 10 (decision cada 0,5 s, 4 muestras del filtro, histeresis 0,05,
modo perezoso 0,05). `max_replan` y `espera` se fijaron de antemano (README).

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 --workers 16 \
      --eval-set data/eval/eval_set_v2.json --model "sinpol:hipotesis=4:residuo=1" --outdir runs/robustez/sinpol/base
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _d in ("experiments/07_benchmark", "experiments/10_rollout", "src"):
    sys.path.insert(0, str(ROOT / _d))

from clasico import PAR_SEGUIDOR, _curvature, orden_seguidor, split_segments  # noqa: E402
from identificador import FiltroVehiculo  # noqa: E402
from simulador import CHOQUE, D_ABS, EXITO, VIVO, SimLote  # noqa: E402

from headland_rl.classical.hybrid_astar import plan  # noqa: E402
from headland_rl.envs.params import EpisodeParams, VehicleParams  # noqa: E402

VEH_FILAS = ("L", "delta_max", "tau_v", "tau_delta")


@dataclass
class Plan:
    """Un plan de Hybrid A* partido en tramos, y por donde va el seguidor en el (tramo k, punto idx)."""
    segs: list
    nombre: str
    k: int = 0
    idx: int = 0


class PlanificadorClasico:
    def __init__(self, env, cada: int = 5, hipotesis: int = 4, particulas: int = 512, sens: float = 0.0,
                 horizonte: int = 300, histeresis: float = 0.05, perezoso: float = 0.05, residuo: int = 0,
                 max_replan: int = 6, espera: int = 20, margenes: tuple[float, ...] = (0.0, 0.10, 0.20),
                 bombilla: int = 1, max_exp: int = 200_000, steer_pen: float = 2.0):
        """max_replan: replanificaciones por episodio ademas del plan inicial; espera: pasos minimos entre dos.
        sens: ruido de sensores que el filtro da por sabido (como en el experimento 10). residuo=1: el simulador
        interno anade la correccion aprendida mientras conduce (como la septima ronda)."""
        from headland_rl.envs.reservada import NOMINAL_SENSOR

        self.env, self.base = env, env.unwrapped
        b = self.base
        self.cada, self.hipotesis, self.horizonte = int(cada), int(hipotesis), int(horizonte)
        self.histeresis, self.perezoso, self.residuo = float(histeresis), float(perezoso), bool(int(residuo))
        self.max_replan, self.espera = int(max_replan), int(espera)
        self.margenes, self.bombilla = tuple(margenes), bool(int(bombilla))
        self.max_exp, self.steer_pen = int(max_exp), float(steer_pen)
        self.pf = FiltroVehiculo(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=int(particulas),
                                 ruido=NOMINAL_SENSOR.scaled(float(sens)).as_tuple_si() if sens else None)
        self.extra: dict = {}

    # ------------------------------------------------------------------ episodio
    def _reset(self) -> None:
        b = self.base
        semilla = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
        self.pf.rng = np.random.default_rng(semilla + 1)
        self.pf.reset()
        self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max
        self.planes: list[Plan] = []
        self.choice: Plan | None = None
        self.hip, self.res, self.veh = None, None, None
        self.n_planes = self.n_replans = self.n_perezosos = self.n_cambios = self.pasos_parado = 0
        self.t_replan = -10 ** 9
        self.sin_camino = None  # (pose, radio de giro) del ultimo intento sin camino: no se repite igual
        self.t_plan_s = self.t_astar_s = 0.0
        self.enviadas: list = []
        self.previo = None

    def _modelo(self, h: dict) -> VehicleParams:
        """Vehiculo que creen conducir el seguidor y Hybrid A*: la ficha del vehiculo (tamano, velocidades) con
        la batalla efectiva, el giro maximo y los retardos mas probables segun el filtro."""
        return replace(self.base.params.vehicle, L=float(h["L"]), delta_max_deg=math.degrees(float(h["delta_max"])),
                       tau_v=float(h["tau_v"]), tau_delta=float(h["tau_delta"]))

    def _replanificar(self) -> None:
        """Planes nuevos desde la pose actual con el vehiculo identificado; sustituyen a los anteriores."""
        b = self.base
        t0 = time.perf_counter()
        start = np.array(b.estado_medido()[:3], dtype=float)
        p = EpisodeParams(vehicle=self.veh, crop=b.params.crop)
        nuevos: list[Plan] = []
        for m in self.margenes:
            poses, _ = plan(p, start=start, max_exp=self.max_exp, max_segments=5, margin=m, steer_pen=self.steer_pen)
            if poses is None or len(poses) < 2:
                break  # con mas holgura tampoco habra camino
            nuevos.append(self._plan(poses, f"m{m:g}"))
        if self.bombilla and nuevos:
            poses, _ = plan(p, start=start, max_exp=self.max_exp // 4, max_segments=1, margin=0.10,
                            steer_pen=self.steer_pen)
            if poses is not None and len(poses) > 1:
                nuevos.append(self._plan(poses, "bombilla"))
        self.sin_camino = None if nuevos else (start, self.veh.r_min)
        self.planes, self.choice = nuevos, None
        self.t_replan = b._steps
        self.t_astar_s += time.perf_counter() - t0

    @staticmethod
    def _plan(poses: np.ndarray, nombre: str) -> Plan:
        return Plan([(pts, d, _curvature(pts)) for pts, d in split_segments(poses)], nombre)

    def _puede_replanificar(self) -> bool:
        b = self.base
        if self.n_replans >= self.max_replan or b._steps - self.t_replan < self.espera:
            return False
        if abs(b.estado_medido()[3]) > 0.05:  # se replanifica parado, como el clasico
            return False
        if self.sin_camino is not None:
            # el ultimo intento no encontro camino: solo se repite si el vehiculo se ha movido o el filtro ha
            # cambiado de idea sobre cuanto gira
            pose, r = self.sin_camino
            movido = math.hypot(*(b.estado_medido()[:2] - pose[:2])) > 0.3
            if not movido and abs(self.veh.r_min - r) < 0.03 * r:
                return False
        return True

    # ------------------------------------------------------------------ imaginar
    def _norm(self, v: float, delta: float) -> tuple[float, float]:
        veh = self.base.params.vehicle
        return (v / veh.v_max if v >= 0 else v / veh.v_rev_max), delta / D_ABS

    def _simular(self, cands: list, H: int) -> tuple[np.ndarray, np.ndarray]:
        """Nota (K, nh) y exito (K, nh) de cada candidata (un Plan, o None = parar) con cada vehiculo imaginado.
        Misma nota que el experimento 10: exito (2 + holgura) > sin terminar (0,5-1) > choque (0-0,5)."""
        b, hips = self.base, self.hip
        K, nh = len(cands), len(hips)
        sim = SimLote(EpisodeParams(vehicle=b.params.vehicle, crop=b.params.crop), b.dt, b.max_steps, b._cur_pos,
                      b._cur_ang, b.min_gear_time, (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.res = self.res

        def fila(c):
            return np.tile([float(h[c]) for h in hips], K)

        un = {c: fila(c) for c in hips[0] if c not in VEH_FILAS + ("holgura",)}
        sim.cargar(K * nh, b.estado_medido(), b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches,
                   un=un, ordenes=np.array(self.enviadas[-3:]) if self.enviadas else None, holgura=fila("holgura"),
                   veh={c: fila(c) for c in VEH_FILAS})
        kk = np.repeat([c.k if c is not None else 0 for c in cands], nh)
        ii = np.repeat([c.idx if c is not None else 0 for c in cands], nh)
        a = np.zeros((K * nh, 2))
        for _ in range(H):
            vivos = np.flatnonzero(sim.fin == VIVO)
            if len(vivos) == 0:
                break
            quietos = True  # todas las vivas han acabado su plan (o son parar) y estan paradas: ya no cambia nada
            a[:] = 0.0
            for r in vivos:
                c = cands[r // nh]
                if c is None:
                    a[r, 1] = min(max(sim.d[r] / D_ABS, -1.0), 1.0)
                elif kk[r] < len(c.segs):
                    v, d, kk[r], ii[r], _ = orden_seguidor((sim.x[r], sim.y[r], sim.th[r], sim.v[r], sim.d[r]),
                                                           c.segs, int(kk[r]), int(ii[r]), self.veh, **PAR_SEGUIDOR)
                    a[r] = self._norm(v, d)
                    quietos = False
                if abs(sim.v[r]) > 1e-3:
                    quietos = False
            if quietos:
                break
            sim.paso(a)
        ex, ch = sim.fin == EXITO, sim.fin == CHOQUE
        s = 1.0 - 0.5 * np.minimum(sim.dpos(), 20.0) / 20.0
        s = np.where(ex, 2.0 + np.minimum(sim.margen, 0.3), s)
        s = np.where(ch, 0.5 * sim.n / H, s)
        return s.reshape(K, nh), ex.reshape(K, nh)

    def _elegir(self, cands: list, s: np.ndarray) -> int:
        best = int(np.argmax(s))
        cur = next((i for i, c in enumerate(cands) if c is self.choice), None)
        return cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best

    def _planificar(self) -> None:
        t0 = time.perf_counter()
        b = self.base
        self.pf.rejuvenecer()
        self.hip = self.pf.hipotesis(1 + self.hipotesis)
        if self.residuo:
            self.res = self.pf.residuo()
        self.veh = self._modelo(self.hip[0])
        if self.n_planes == 0:
            self._replanificar()
        H = max(min(self.horizonte, b.max_steps - b._steps), 1)
        if self.perezoso > 0 and self.choice is not None:
            S1, _ = self._simular([self.choice], H)
            if S1.min() >= 2.0 + self.perezoso:  # lo que hace sigue acabando bien con todos los vehiculos
                self.n_perezosos += 1
                self.n_planes += 1
                self.t_plan_s += time.perf_counter() - t0
                return
        cands = self.planes + [None]
        S, _ = self._simular(cands, H)
        sel = self._elegir(cands, S.mean(axis=1))
        if cands[sel] is None and self._puede_replanificar():
            self.n_replans += 1
            self._replanificar()
            cands = self.planes + [None]
            S, _ = self._simular(cands, H)
            sel = self._elegir(cands, S.mean(axis=1))
        if cands[sel] is not self.choice:
            self.n_cambios += 1
        self.choice = cands[sel]
        self.n_planes += 1
        self.t_plan_s += time.perf_counter() - t0

    # ------------------------------------------------------------------ conducir
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        if self.previo is not None:
            t0 = time.perf_counter()
            self.pf.observar(*self.previo, b.estado_medido())
            self.t_plan_s += time.perf_counter() - t0
        if b._steps % self.cada == 0:
            self._planificar()
        est = b.estado_medido()
        a = np.array([0.0, min(max(est[4] / D_ABS, -1.0), 1.0)])
        for p in self.planes:  # todos los planes siguen al vehiculo; solo el elegido manda
            if p.k < len(p.segs):
                v, d, p.k, p.idx, _ = orden_seguidor(est, p.segs, p.k, p.idx, self.veh, **PAR_SEGUIDOR)
                if p is self.choice:
                    a = np.array(self._norm(v, d))
            elif p is self.choice:
                a = np.zeros(2)
        if self.choice is None:
            self.pasos_parado += 1
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        self.enviadas = (self.enviadas + [a.astype(np.float64)])[-3:]
        self.previo = (est, int(b._gear), self.enviadas[-1])
        n = b._steps + 1
        v, un = b.params.vehicle, b.unmodeled
        real = (np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta]) - self.pf.lo) / self.pf.w
        self.extra = {"planes": self.n_planes, "cambios": self.n_cambios, "replans": self.n_replans,
                      "candidatas": len(self.planes), "frac_parado": self.pasos_parado / n,
                      "frac_perezoso": self.n_perezosos / max(self.n_planes, 1),
                      "ms_plan": 1000 * self.t_plan_s / max(self.n_planes, 1), "s_astar": self.t_astar_s,
                      "elegido": self.choice.nombre if self.choice is not None else "parar",
                      "err_filtro": float(np.abs(self.pf.media_vehiculo() - real).mean())}
        return a


def make_policy(env, spec: str = "") -> PlanificadorClasico:
    """spec = '[hipotesis=M][:particulas=n][:sens=x][:residuo=0|1][:perezoso=x][:max_replan=n][:espera=n]
    [:bombilla=0|1][:cada=n]'."""
    kw = dict(p.split("=", 1) for p in spec.split(":") if "=" in p)
    conv = {"cada": int, "hipotesis": int, "particulas": int, "sens": float, "horizonte": int, "histeresis": float,
            "perezoso": float, "residuo": int, "max_replan": int, "espera": int, "bombilla": int, "max_exp": int}
    return PlanificadorClasico(env, **{k: conv[k](v) for k, v in kw.items()})
