"""Simulador interno por lotes y politicas en numpy para el rollout (experimento 10).

SimLote avanza a la vez K copias del vehiculo NOMINAL: modelo bicicleta con retardos de primer orden,
cambio de marcha, huella completa y el mapa del vinedo, sin dinamica no modelada. Reproduce paso a paso
HeadlandTurnEnv.step con `unmodeled` a cero y orden de volante por posicion (lo comprueba
tests/test_rollout.py). Es lo que el vehiculo "imagina" con el mapa y su estimacion del vehiculo.
Opcionalmente, cada copia puede tener su propia dinamica no modelada y su propio vehiculo (batalla, giro
maximo y constantes de tiempo), para imaginar varios vehiculos posibles en el mismo lote.

Actores apila K politicas MLP de SB3 (E_pert: 19 -> 64 -> 64 -> 2, tanh) para evaluarlas en una pasada.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from headland_rl.envs.geometry import _footprint_local  # noqa: E402
from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG, V_DEADBAND, V_STOP  # noqa: E402
from headland_rl.envs.params import EpisodeParams  # noqa: E402

D_ABS = math.radians(DEFAULT_DELTA_ABS_DEG)  # escala del volante en NormalizedActions
VIVO, EXITO, CHOQUE, TIEMPO = 0, 1, 2, 3


class SimLote:
    """K vehiculos nominales en el mismo vinedo. Acciones normalizadas en [-1, 1] (como NormalizedActions)."""

    def __init__(self, params: EpisodeParams, dt: float, max_steps: int, pos_tol: float, ang_tol: float,
                 min_gear_time: float = 0.0, v_norm: tuple[float, float] = (0.83, 0.5)):
        veh, crop = params.vehicle, params.crop
        self.dt, self.max_steps, self.pos_tol, self.ang_tol = dt, max_steps, pos_tol, ang_tol
        self.min_gear_time = min_gear_time
        self.vn, self.vr = v_norm  # v_max y v_rev_max del vehiculo fijo (NormalizedActions)
        self.v_max, self.v_rev, self.d_lim, self.L = veh.v_max, veh.v_rev_max, veh.delta_max, veh.L
        self.gear_time, self.tau_delta = veh.gear_switch_time, veh.tau_delta
        self.a_v = 1.0 - math.exp(-dt / max(veh.tau_v, 1e-6))
        self.a_d = 1.0 - math.exp(-dt / max(veh.tau_delta, 1e-6))
        local = _footprint_local(veh.L, veh.front_overhang, veh.rear_overhang, veh.width, 0.05)
        self.lx, self.ly = local[:, 0][None], local[:, 1][None]
        self.fo, self.ro, self.ancho = veh.front_overhang, veh.rear_overhang, veh.width
        self.rs, self.H = crop.row_spacing, crop.headland_width
        self.top, self.depth, self.xm = crop.headland_width + crop.y_margin_top, crop.crop_depth, crop.x_margin
        self.xg = crop.n_lanes * crop.row_spacing
        self.fh = (crop.row_spacing - crop.row_width) / 2.0
        # fin de calle oblicuo (CropParams.end_angle_deg): las filas acaban en y = x_fila * tb y el borde de la
        # cabecera es paralelo a esa linea, a `top` medido en perpendicular (ver envs/geometry.py)
        ang = math.radians(getattr(crop, "end_angle_deg", 0.0))
        self.tb = math.tan(ang) if ang else 0.0
        self.sec = math.sqrt(1.0 + self.tb * self.tb)
        self.goal = np.array([self.xg, self.xg * self.tb, -math.pi / 2.0])
        # correccion cinematica aprendida (FiltroVehiculo.residuo): (a, b, cx, cy, e0, e1, e2) o None
        self.res = None
        # experimento 16: objeto con actuadores(sim, v, d, v_t, d_cmd, a_d) -> (v, d) y cinematica(sim, x, y, th, v,
        # d_eff, cos, sin) -> (x, y, th), que se aplican tras la fisica de cada paso (solo con `un`). Reciben lo que
        # predice la fisica y devuelven lo que ocurre; sim.v, sim.d, sim.th... son todavia los de antes del paso.
        # Lo usan la correccion con base aprendida y la familia de perturbaciones con la que se entrena
        self.gancho = None

    def cargar(self, k: int, state: np.ndarray, gear: int, gear_timer: float, time_in_gear: float, steps: int,
               n_switches: int = 0, un: dict | None = None, ordenes: np.ndarray | None = None,
               holgura: float | np.ndarray | None = None, veh: dict | None = None, rv: dict | None = None,
               rng_rv: np.random.Generator | None = None, sesgo: np.ndarray | None = None) -> None:
        """Las K copias parten del mismo estado (el del vehiculo real).

        `rv` (opcional, con `un`): dinamica RESERVADA exacta, {campo de ReservedDynamics: escalar o array (K,)}.
        Solo sirve para medir el techo de un modelo interno perfecto (experimento 16); las sacudidas del rumbo
        se sortean con `rng_rv` (sin el, no se imaginan).
        `sesgo` (K, 2), opcional: error de posicion que se supone en cada copia (experimento 16, parte D). El
        estado que se da es el MEDIDO; la copia k esta en realidad en (x, y) - sesgo[k], y con esa posicion se
        comprueban choques y llegada. Las politicas siguen viendo la posicion medida (obs).

        Hipotesis de dinamica no modelada (opcional): `un` = {campo de UnmodeledDynamics: array (K,)}, una por
        copia. `ordenes` (D, 2): ultimas acciones normalizadas enviadas, la mas reciente al final (alimentan el
        retardo); `holgura`: angulo efectivo de las ruedas con holgura (por defecto, el del volante).
        `veh` (opcional): vehiculo de cada copia, {L, delta_max [rad], tau_v, tau_delta: array (K,)}; sustituye
        al de `params` (la huella cambia con la batalla)."""
        if veh is not None:
            self._vehiculos(k, veh)
        s = np.asarray(state, np.float64)
        self.x, self.y, self.th, self.v, self.d = (np.full(k, s[i]) for i in range(5))
        self.sx = self.sy = 0.0
        if sesgo is not None:
            sg = np.asarray(sesgo, np.float64)
            self.sx, self.sy = sg[:, 0].copy(), sg[:, 1].copy()
            self.x, self.y = self.x - self.sx, self.y - self.sy
        self.gear = np.full(k, int(gear))
        self.gtimer = np.full(k, float(gear_timer))
        self.tig = np.full(k, float(time_in_gear))
        self.steps = np.full(k, int(steps))
        self.nsw = np.full(k, int(n_switches))
        self.fin = np.zeros(k, int)  # VIVO / EXITO / CHOQUE / TIEMPO
        self.motivo = np.zeros(k, int)  # 1 borde sup., 2 borde inf., 3 lateral, 4 fila
        self.margen = np.full(k, np.inf)  # holgura minima a cualquier limite durante lo simulado [m]
        self.fila = np.full(k, np.inf)  # holgura minima a las filas (como min_row_dist del entorno)
        self.n = np.zeros(k, int)  # pasos simulados
        self._o = np.empty((k, 12))
        self.un = None
        if un is not None:
            self.un = {c: np.broadcast_to(np.asarray(v, np.float64), (k,)).copy() for c, v in un.items()}
            u = self.un
            self.delay = u["delay_steps"].astype(int)
            self._db, self._sl, self._lag = u["deadband_mps"], u["slope_bias_mps"], u["lag_speed_gain"]
            self._db_on, self._sl_on = self._db > 0, self._sl > 0
            self._b = np.radians(u["backlash_deg"])
            self._b_on = self._b > 0
            self._k_slip, self._k_sub = 1.0 - u["slip_long"], 1.0 - u["understeer"]
            dmax = int(self.delay.max()) if k else 0
            # cola de ordenes (v_cmd, delta_cmd) circular: entre pasos, B[:, (p - j) % D] es la enviada hace j + 1
            # pasos; al aplicar un paso, p avanza y B[:, p] es la de ahora. Antes del episodio, ceros (como la cola
            # del entorno)
            self._D, self._p = dmax + 1, 0
            self.B = np.zeros((k, dmax + 1, 2))
            if ordenes is not None and dmax > 0:
                o = np.asarray(ordenes, np.float64)[::-1][:dmax]  # la mas reciente primero
                v, d = self._fisicas(np.broadcast_to(o[None], (k,) + o.shape))
                ranura = (-np.arange(len(o))) % self._D
                self.B[:, ranura, 0], self.B[:, ranura, 1] = v, d
            self._filas = np.arange(k)
            self.bl = np.broadcast_to(np.asarray(self.d if holgura is None else holgura, np.float64), (k,)).copy()
        self.rv = None
        if rv is not None and un is not None:
            g = {c: np.broadcast_to(np.asarray(v, np.float64), (k,)).copy() for c, v in rv.items()}
            dl = np.broadcast_to(np.asarray(self.d_lim, np.float64), (k,))
            self._rate = np.radians(g["steer_rate_deg_s"]) * self.dt  # giro maximo del actuador en un paso
            self._rate_on = self._rate > 0
            self._d_lo = -dl * (1.0 + np.minimum(g["steer_asym"], 0.0))
            self._d_hi = dl * (1.0 - np.maximum(g["steer_asym"], 0.0))
            self._off, self._gain = np.radians(g["steer_offset_deg"]), 1.0 + g["speed_gain"]
            ang = np.radians(g["drift_dir_deg"])
            self._drx, self._dry = g["drift_mps"] * np.cos(ang), g["drift_mps"] * np.sin(ang)
            self._yaw = np.radians(g["yaw_noise_dps"])
            self._rng_rv = rng_rv if (rng_rv is not None and bool((self._yaw > 0).any())) else None
            self.rv = g

    def _vehiculos(self, k: int, veh: dict) -> None:
        """Un vehiculo por copia: batalla, giro maximo y constantes de tiempo; huella segun la batalla."""
        g = {c: np.broadcast_to(np.asarray(veh[c], np.float64), (k,)).copy() for c in ("L", "delta_max", "tau_v",
                                                                                       "tau_delta")}
        self.L, self.d_lim, self.tau_delta = g["L"], g["delta_max"], g["tau_delta"]
        self.a_v = 1.0 - np.exp(-self.dt / np.maximum(g["tau_v"], 1e-6))
        self.a_d = 1.0 - np.exp(-self.dt / np.maximum(g["tau_delta"], 1e-6))
        huellas = {Lv: _footprint_local(float(Lv), self.fo, self.ro, self.ancho, 0.05) for Lv in np.unique(self.L)}
        P = max(len(f) for f in huellas.values())
        self.lx, self.ly = np.empty((k, P)), np.empty((k, P))
        for Lv, f in huellas.items():  # se rellena repitiendo el ultimo punto para apilar huellas distintas
            f = np.vstack([f, np.repeat(f[-1:], P - len(f), axis=0)])
            m = self.L == Lv
            self.lx[m], self.ly[m] = f[:, 0], f[:, 1]

    def _fisicas(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Acciones normalizadas (K, ..., 2) -> ordenes v_cmd y delta_cmd recortadas a los limites del vehiculo."""
        a0, a1 = a[..., 0], a[..., 1]
        v = np.minimum(np.maximum(np.where(a0 >= 0, a0 * self.vn, a0 * self.vr), -self.v_rev), self.v_max)
        dl = self.d_lim if np.ndim(self.d_lim) == 0 else self.d_lim.reshape((-1,) + (1,) * (a.ndim - 2))
        return v, np.minimum(np.maximum(a1 * D_ABS, -dl), dl)

    def obs(self, out: np.ndarray | None = None) -> np.ndarray:
        """Observacion base (K, 12), como HeadlandTurnEnv._get_obs. Con `out` (K, >= 12), se escribe en sus 12
        primeras columnas (sin copias)."""
        o = self._o if out is None else out
        dth = (self.goal[2] - self.th + math.pi) % (2 * math.pi) - math.pi
        xm, ym = self.x + self.sx, self.y + self.sy  # lo que mide el vehiculo (con el error de posicion supuesto)
        o[:, 0], o[:, 1], o[:, 2], o[:, 3] = xm, ym, np.cos(self.th), np.sin(self.th)
        o[:, 4], o[:, 5], o[:, 6], o[:, 7] = self.v, self.d, self.goal[0] - xm, self.goal[1] - ym
        o[:, 8], o[:, 9], o[:, 10] = np.cos(dth), np.sin(dth), self.gear
        o[:, 11] = self.gtimer / max(self.gear_time, 1e-6)
        return o

    def paso(self, a: np.ndarray) -> None:
        """Avanza un paso las copias vivas con las acciones normalizadas a (K, 2). Las copias terminadas no
        cambian (lo que se calcule para ellas se descarta)."""
        vivo = self.fin == VIVO
        if not vivo.any():
            return
        todos = bool(vivo.all())
        dt = self.dt
        v_cmd, d_cmd = self._fisicas(np.minimum(np.maximum(np.asarray(a, np.float64), -1.0), 1.0))
        if self.un is not None:
            # retardo de las ordenes y zona muerta del acelerador
            self._p = (self._p + 1) % self._D
            self.B[:, self._p, 0], self.B[:, self._p, 1] = v_cmd, d_cmd
            r = (self._p - self.delay) % self._D
            v_cmd, d_cmd = self.B[self._filas, r, 0], self.B[self._filas, r, 1]
            v_cmd = np.where(self._db_on & (np.abs(v_cmd) < self._db), 0.0, v_cmd)
        # cambio de marcha (HeadlandTurnEnv.step)
        want = np.where(v_cmd > V_DEADBAND, 1, np.where(v_cmd < -V_DEADBAND, -1, 0))
        sw = (want != 0) & (want != self.gear)
        v_t = np.where(sw, 0.0, v_cmd)
        can = sw & (np.abs(self.v) < V_STOP) & (self.tig >= self.min_gear_time - 1e-9)
        gt = np.where(sw, np.where(can, self.gtimer + dt, self.gtimer), 0.0)
        hecho = can & (gt >= self.gear_time - 1e-9)
        gear = np.where(hecho, want, self.gear)
        gt = np.where(hecho, 0.0, gt)
        tig = np.where(hecho, 0.0, self.tig) + dt
        nsw = self.nsw + hecho
        # actuadores de primer orden y cinematica de bicicleta
        cth, sth = np.cos(self.th), np.sin(self.th)
        if self.un is None:
            v = self.v + (v_t - self.v) * self.a_v
            d = self.d + (d_cmd - self.d) * self.a_d
            d = np.minimum(np.maximum(d, -self.d_lim), self.d_lim)
            v = np.minimum(np.maximum(v, -self.v_rev), self.v_max)
            x = self.x + v * cth * dt
            y = self.y + v * sth * dt
            th = self.th + (v / self.L) * np.tan(d) * dt
        else:  # mismas formulas que HeadlandTurnEnv.step con la dinamica no modelada
            a_d = 1.0 - np.exp(-dt / np.maximum(self.tau_delta * (1.0 + self._lag * np.abs(self.v) / self.v_max),
                                                1e-6))
            v_t = np.where(self._sl_on & (v_t != 0.0), v_t - self._sl * sth, v_t)
            v = self.v + (v_t - self.v) * self.a_v
            d = self.d + (d_cmd - self.d) * a_d
            if self.rv is None:
                d = np.minimum(np.maximum(d, -self.d_lim), self.d_lim)
            else:  # reservada: el actuador no gira mas rapido que su limite y un tope puede quedar mas corto
                d = np.where(self._rate_on, np.minimum(np.maximum(d, self.d - self._rate), self.d + self._rate), d)
                d = np.minimum(np.maximum(d, self._d_lo), self._d_hi)
            v = np.minimum(np.maximum(v, -self.v_rev), self.v_max)
            if self.gancho is not None:  # lo que la fisica no explica de la respuesta de la velocidad y el volante
                v, d = self.gancho.actuadores(self, v, d, v_t, d_cmd, a_d)
            b = self._b
            bl = np.where(d > self.bl + b, d - b, np.where(d < self.bl - b, d + b, self.bl))
            self.bl = np.where(self._b_on, bl, self.bl)
            d_eff = np.where(self._b_on, self.bl, d)
            v_disp = v * self._k_slip
            if self.rv is not None:  # reservada: ruedas descentradas y avance distinto del que marcan las ruedas
                d_eff = d_eff + self._off
                v_disp = v_disp * self._gain
            x = self.x + v_disp * cth * dt
            y = self.y + v_disp * sth * dt
            th = self.th + (v_disp / self.L) * np.tan(d_eff) * self._k_sub * dt
            if self.rv is not None:  # reservada: deriva y sacudidas del rumbo, proporcionales a la velocidad
                kk = np.abs(v) / self.v_max
                x = x + self._drx * kk * dt
                y = y + self._dry * kk * dt
                if self._rng_rv is not None:
                    th = th + self._yaw * kk * dt * self._rng_rv.normal(size=len(th))
            if self.gancho is not None:  # ... y del desplazamiento y el giro
                x, y, th = self.gancho.cinematica(self, x, y, th, v, d_eff, cth, sth)
        if self.res is not None:
            # lo que el modelo no explica, segun lo visto en el episodio (mismas formulas que residuo())
            ra, rb, rcx, rcy, re0, re1, re2 = np.asarray(self.res).T  # (7,) comun o (K, 7), una por copia
            av = np.abs(v)
            x = x + dt * (ra * v * cth - rb * v * sth + rcx * av)
            y = y + dt * (ra * v * sth + rb * v * cth + rcy * av)
            th = th + dt * (re0 * v + re1 * v * np.tan(d if self.un is None else d_eff) + re2 * av)
        th = (th + math.pi) % (2 * math.pi) - math.pi
        steps = self.steps + 1
        # huella completa: colision y holguras
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        px = x[:, None] + c * self.lx - s * self.ly
        py = y[:, None] + s * self.lx + c * self.ly
        pmin, pmax = px.min(1), px.max(1)
        side = (pmin < -self.xm) | (pmax > self.xg + self.xm)
        dc = np.abs(px - np.round(px / self.rs) * self.rs)
        if self.tb == 0.0:
            top = (py > self.top).any(1)
            bot = (py < -self.depth).any(1)
            crop = py < 0.0
            libre_arriba = self.top - py.max(1)
        else:  # fin de calle oblicuo, como check_footprint_collision
            rel = py - px * self.tb
            top = (rel > self.top * self.sec).any(1)
            bot = (rel < -self.depth).any(1)
            crop = py < (np.floor(px / self.rs) + 0.5) * self.rs * self.tb
            libre_arriba = self.top - rel.max(1) / self.sec  # distancia perpendicular al borde de la cabecera
        vine = (crop & (dc > self.fh)).any(1)
        col = top | bot | side | vine
        motivo = np.where(top, 1, np.where(bot, 2, np.where(side, 3, np.where(vine, 4, 0))))
        fila = np.where(crop.any(1), np.maximum(0.0, np.where(crop, self.fh - dc, np.inf).min(1)), np.inf)
        margen = np.minimum(np.minimum(np.minimum(fila, libre_arriba), pmin + self.xm),
                            self.xg + self.xm - pmax)
        dpos = np.hypot(x - self.goal[0], y - self.goal[1])
        dth = np.abs((th - self.goal[2] + math.pi) % (2 * math.pi) - math.pi)
        exito = (dpos < self.pos_tol) & (dth < self.ang_tol) & ~col
        fin = np.where(exito, EXITO, np.where(col, CHOQUE, np.where(steps >= self.max_steps, TIEMPO, VIVO)))
        # solo cambian las copias vivas
        nuevos = (("x", x), ("y", y), ("th", th), ("v", v), ("d", d), ("gear", gear), ("gtimer", gt),
                  ("tig", tig), ("nsw", nsw), ("steps", steps), ("fin", fin), ("motivo", motivo))
        if todos:
            for k, val in nuevos:
                setattr(self, k, val)
            self.fila = np.minimum(self.fila, fila)
            self.margen = np.minimum(self.margen, margen)
            self.n = self.n + 1
        else:
            for k, val in nuevos:
                setattr(self, k, np.where(vivo, val, getattr(self, k)))
            self.fila = np.where(vivo, np.minimum(self.fila, fila), self.fila)
            self.margen = np.where(vivo, np.minimum(self.margen, margen), self.margen)
            self.n = self.n + vivo

    def dpos(self) -> np.ndarray:
        return np.hypot(self.x - self.goal[0], self.y - self.goal[1])


class Actores:
    """K politicas MLP de SB3 (tanh, sin normalizar la observacion) apiladas; salida determinista recortada a
    [-1, 1], como PPO.predict(deterministic=True) con gSDE."""

    def __init__(self, models: list):
        def g(m, k):
            return m.policy.state_dict()[k].detach().cpu().numpy().astype(np.float64)

        self.W1 = np.stack([g(m, "mlp_extractor.policy_net.0.weight").T for m in models])
        self.b1 = np.stack([g(m, "mlp_extractor.policy_net.0.bias") for m in models])
        self.W2 = np.stack([g(m, "mlp_extractor.policy_net.2.weight").T for m in models])
        self.b2 = np.stack([g(m, "mlp_extractor.policy_net.2.bias") for m in models])
        self.W3 = np.stack([g(m, "action_net.weight").T for m in models])
        self.b3 = np.stack([g(m, "action_net.bias") for m in models])

    def __call__(self, obs: np.ndarray, idx: np.ndarray) -> np.ndarray:
        h = np.tanh(np.einsum("ki,kij->kj", obs, self.W1[idx]) + self.b1[idx])
        h = np.tanh(np.einsum("ki,kij->kj", h, self.W2[idx]) + self.b2[idx])
        return np.clip(np.einsum("ki,kij->kj", h, self.W3[idx]) + self.b3[idx], -1.0, 1.0)
