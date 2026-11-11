"""Simulador interno por lotes y politicas en numpy para el rollout (experimento 10).

SimLote avanza a la vez K copias del vehiculo NOMINAL: modelo bicicleta con retardos de primer orden,
cambio de marcha, huella completa y el mapa del vinedo, sin dinamica no modelada. Reproduce paso a paso
HeadlandTurnEnv.step con `unmodeled` a cero y orden de volante por posicion (lo comprueba
tests/test_rollout.py). Es lo que el vehiculo "imagina" con el mapa y su estimacion del vehiculo.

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
        self.rs, self.H = crop.row_spacing, crop.headland_width
        self.top, self.depth, self.xm = crop.headland_width + crop.y_margin_top, crop.crop_depth, crop.x_margin
        self.xg = crop.n_lanes * crop.row_spacing
        self.fh = (crop.row_spacing - crop.row_width) / 2.0
        self.goal = np.array([self.xg, 0.0, -math.pi / 2.0])

    def cargar(self, k: int, state: np.ndarray, gear: int, gear_timer: float, time_in_gear: float, steps: int,
               n_switches: int = 0, un: dict | None = None, ordenes: np.ndarray | None = None,
               holgura: float | np.ndarray | None = None) -> None:
        """Las K copias parten del mismo estado (el del vehiculo real).

        Hipotesis de dinamica no modelada (opcional): `un` = {campo de UnmodeledDynamics: array (K,)}, una por
        copia. `ordenes` (D, 2): ultimas acciones normalizadas enviadas, la mas reciente al final (alimentan el
        retardo); `holgura`: angulo efectivo de las ruedas con holgura (por defecto, el del volante)."""
        s = np.asarray(state, np.float64)
        self.x, self.y, self.th, self.v, self.d = (np.full(k, s[i]) for i in range(5))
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
        self.un = None
        if un is not None:
            self.un = {c: np.broadcast_to(np.asarray(v, np.float64), (k,)).copy() for c, v in un.items()}
            self.delay = self.un["delay_steps"].astype(int)
            dmax = int(self.delay.max()) if k else 0
            # al aplicar el paso t, B[:, j] = orden (v_cmd, delta_cmd) enviada en t - j; entre pasos, B[:, j] es la
            # de hace j + 1 pasos. Antes del episodio, ceros (como la cola del entorno)
            self.B = np.zeros((k, dmax + 1, 2))
            if ordenes is not None and dmax > 0:
                o = np.asarray(ordenes, np.float64)[::-1][:dmax]  # la mas reciente primero
                self.B[:, :len(o)] = self._fisicas(o)[None]
            self.bl = np.broadcast_to(np.asarray(self.d if holgura is None else holgura, np.float64), (k,)).copy()

    def _fisicas(self, a: np.ndarray) -> np.ndarray:
        """Acciones normalizadas (..., 2) -> ordenes (v_cmd, delta_cmd) recortadas a los limites del vehiculo."""
        v = np.where(a[..., 0] >= 0, a[..., 0] * self.vn, a[..., 0] * self.vr)
        return np.stack([np.clip(v, -self.v_rev, self.v_max),
                         np.clip(a[..., 1] * D_ABS, -self.d_lim, self.d_lim)], axis=-1)

    def obs(self) -> np.ndarray:
        """Observacion base (K, 12), como HeadlandTurnEnv._get_obs."""
        dth = (self.goal[2] - self.th + math.pi) % (2 * math.pi) - math.pi
        switch = self.gtimer / max(self.gear_time, 1e-6)
        return np.stack([self.x, self.y, np.cos(self.th), np.sin(self.th), self.v, self.d,
                         self.goal[0] - self.x, self.goal[1] - self.y, np.cos(dth), np.sin(dth),
                         self.gear.astype(np.float64), switch], axis=1)

    def paso(self, a: np.ndarray) -> None:
        """Avanza un paso las copias vivas con las acciones normalizadas a (K, 2)."""
        vivo = self.fin == VIVO
        if not vivo.any():
            return
        dt = self.dt
        cmd = self._fisicas(np.clip(np.asarray(a, np.float64), -1.0, 1.0))
        un = self.un
        if un is not None:
            # retardo de las ordenes y zona muerta del acelerador
            B = np.roll(self.B, 1, axis=1)
            B[:, 0] = cmd
            self.B = np.where(vivo[:, None, None], B, self.B)
            cmd = B[np.arange(len(cmd)), self.delay]
            cmd[:, 0] = np.where((un["deadband_mps"] > 0) & (np.abs(cmd[:, 0]) < un["deadband_mps"]), 0.0, cmd[:, 0])
        v_cmd, d_cmd = cmd[:, 0], cmd[:, 1]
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
        if un is None:
            v = self.v + (v_t - self.v) * self.a_v
            d = self.d + (d_cmd - self.d) * self.a_d
            d = np.clip(d, -self.d_lim, self.d_lim)
            v = np.clip(v, -self.v_rev, self.v_max)
            x = self.x + v * np.cos(self.th) * dt
            y = self.y + v * np.sin(self.th) * dt
            th = self.th + (v / self.L) * np.tan(d) * dt
        else:  # mismas formulas que HeadlandTurnEnv.step con la dinamica no modelada
            a_d = 1.0 - np.exp(-dt / np.maximum(self.tau_delta * (1.0 + un["lag_speed_gain"] * np.abs(self.v) / self.v_max),
                                                1e-6))
            v_t = np.where((un["slope_bias_mps"] > 0) & (v_t != 0.0), v_t - un["slope_bias_mps"] * np.sin(self.th), v_t)
            v = self.v + (v_t - self.v) * self.a_v
            d = self.d + (d_cmd - self.d) * a_d
            d = np.clip(d, -self.d_lim, self.d_lim)
            v = np.clip(v, -self.v_rev, self.v_max)
            b = np.radians(un["backlash_deg"])
            bl = np.where(d > self.bl + b, d - b, np.where(d < self.bl - b, d + b, self.bl))
            self.bl = np.where(vivo & (b > 0), bl, self.bl)
            d_eff = np.where(b > 0, self.bl, d)
            v_disp = v * (1.0 - un["slip_long"])
            x = self.x + v_disp * np.cos(self.th) * dt
            y = self.y + v_disp * np.sin(self.th) * dt
            th = self.th + (v_disp / self.L) * np.tan(d_eff) * (1.0 - un["understeer"]) * dt
        th = (th + math.pi) % (2 * math.pi) - math.pi
        steps = self.steps + 1
        # huella completa: colision y holguras
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        px = x[:, None] + c * self.lx - s * self.ly
        py = y[:, None] + s * self.lx + c * self.ly
        top = (py > self.top).any(1)
        bot = (py < -self.depth).any(1)
        side = ((px < -self.xm) | (px > self.xg + self.xm)).any(1)
        dc = np.abs(px - np.round(px / self.rs) * self.rs)
        crop = py < 0.0
        vine = (crop & (dc > self.fh)).any(1)
        col = top | bot | side | vine
        motivo = np.select([top, bot, side, vine], [1, 2, 3, 4], 0)
        fila = np.where(crop.any(1), np.maximum(0.0, np.where(crop, self.fh - dc, np.inf).min(1)), np.inf)
        margen = np.minimum.reduce([fila, self.top - py.max(1), px.min(1) + self.xm,
                                    self.xg + self.xm - px.max(1)])
        dpos = np.hypot(x - self.goal[0], y - self.goal[1])
        dth = np.abs((th - self.goal[2] + math.pi) % (2 * math.pi) - math.pi)
        exito = (dpos < self.pos_tol) & (dth < self.ang_tol) & ~col
        fin = np.where(exito, EXITO, np.where(col, CHOQUE, np.where(steps >= self.max_steps, TIEMPO, VIVO)))
        # solo cambian las copias vivas
        for k, val in (("x", x), ("y", y), ("th", th), ("v", v), ("d", d), ("gear", gear), ("gtimer", gt),
                       ("tig", tig), ("nsw", nsw), ("steps", steps), ("fin", fin), ("motivo", motivo)):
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
