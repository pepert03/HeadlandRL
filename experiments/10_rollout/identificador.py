"""Identificacion del vehiculo mientras conduce: filtro de particulas con el modelo del simulador interno.

Cada particula es un vehiculo posible:
  - los 4 parametros que estima el alumno: batalla L, giro maximo y constantes de tiempo de velocidad y volante;
  - 6 de la dinamica no modelada: pendiente, deslizamiento, holgura, volante mas lento con la velocidad, zona
    muerta del acelerador y retardo de las ordenes.
El subviraje no se separa de la batalla: el giro depende solo de L / (1 - subviraje), asi que con el movimiento
no se pueden distinguir. El filtro estima la batalla EFECTIVA, la que explica como gira el vehiculo.

En cada paso, cada particula predice el estado siguiente a partir del observado y de la orden enviada, con las
mismas ecuaciones que HeadlandTurnEnv.step, y se repondera segun lo que se parece a lo observado. La velocidad y
el volante observados al final del paso se usan tambien para predecir el movimiento (forzado del profesor dentro
del paso): asi la velocidad, el volante y el movimiento dependen cada uno solo de sus parametros. Cuando quedan
pocas particulas con peso, se remuestrean; antes de cada decision se mueven con Metropolis-Hastings evaluando
todo lo visto en el episodio (resample-move: Gilks y Berzuini, 2001; IBIS: Chopin, 2002). El numero de barridos
sale de un presupuesto fijo de pasos simulados: muchos al principio, cuando la historia es corta, y al menos uno.

Distribucion a priori (fijada antes de ver resultados):
  - vehiculo: en unidades del rango de entrenamiento (0 = minimo, 1 = maximo), normal de media 0,5 y desviacion
    0,5, truncada al rango ampliado en su anchura a cada lado (sin bajar de 0,02 s en las constantes de tiempo).
    Cubre los vehiculos fuera de distribucion sin conocerlos;
  - dinamica no modelada: como al entrenar, cada efecto apagado con probabilidad 1/2; encendido, uniforme entre 0 y
    su maximo (MAX_UNMODELED). Retardo de 0 pasos con probabilidad 1/2 y de 1, 2 o 3 con el resto.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG, V_DEADBAND  # noqa: E402
from headland_rl.envs.params import DomainRanges  # noqa: E402
from headland_rl.envs.unmodeled import MAX_UNMODELED  # noqa: E402

D_ABS = math.radians(DEFAULT_DELTA_ABS_DEG)
VEH = ("L", "delta_max_deg", "tau_v", "tau_delta")
UNM = ("slope_bias_mps", "slip_long", "backlash_deg", "lag_speed_gain", "deadband_mps")
U_LO = np.array([-1.0, -1.0, -0.2, -0.3])  # en unidades del rango de entrenamiento
U_HI = np.array([2.0, 2.0, 2.0, 2.0])
RETARDO_MAX = 3
NV, NU = len(VEH), len(UNM)


class FiltroVehiculo:
    """Filtro de particulas sobre (vehiculo, dinamica no modelada).

    observar(...) con cada transicion; rejuvenecer() antes de planificar; hipotesis(m) devuelve vehiculos para
    imaginar (el de maxima probabilidad a posteriori y m - 1 muestras del posterior)."""

    def __init__(self, dt: float, v_max: float, v_rev: float, ranges: DomainRanges | None = None, n: int = 512,
                 sigma: tuple[float, float, float, float] = (0.006, 0.0015, 0.015, 0.015),
                 presupuesto: int = 307_200, max_barridos: int = 20, semilla: int = 0):
        """sigma: tolerancia del modelo en (posicion [m], rumbo [rad], velocidad [m/s], volante [rad]) por paso
        (elegida en la biblioteca de entrenamiento con F_pert conduciendo: con un tercio acierta mas tarde).
        presupuesto: particulas x pasos de historia evaluados en cada rejuvenecer (por defecto, 2 barridos con 512
        particulas y 300 pasos); da entre 1 y max_barridos barridos."""
        r = ranges or DomainRanges()
        self.dt, self.v_max, self.v_rev = dt, v_max, v_rev
        self.lo = np.array([getattr(r, k)[0] for k in VEH], float)
        self.w = np.array([getattr(r, k)[1] for k in VEH], float) - self.lo
        self.umax = np.array([getattr(MAX_UNMODELED, k) for k in UNM], float)
        self.sp, self.sth, self.sv, self.sd = sigma
        self.n, self.presupuesto, self.max_barridos = int(n), int(presupuesto), int(max_barridos)
        self.rng = np.random.default_rng(semilla)
        self.reset()

    # ------------------------------------------------------------------ a priori
    def _prior(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        U = np.empty((n, NV + NU))
        V = self.rng.normal(0.5, 0.5, (n, NV))
        while True:  # normal truncada por rechazo
            mal = (V < U_LO) | (V > U_HI)
            if not mal.any():
                break
            V[mal] = self.rng.normal(0.5, 0.5, int(mal.sum()))
        U[:, :NV] = V
        U[:, NV:] = np.where(self.rng.random((n, NU)) < 0.5, 0.0, self.rng.random((n, NU)))
        ret = np.where(self.rng.random(n) < 0.5, 0, self.rng.integers(1, RETARDO_MAX + 1, n))
        return U, ret

    @staticmethod
    def _logprior(U: np.ndarray, ret: np.ndarray) -> np.ndarray:
        """Log a priori salvo constantes. Los efectos apagados (0) y encendidos tienen la misma masa (1/2) y el
        encendido es uniforme en (0, 1], asi que solo cuentan el vehiculo, el retardo y los limites."""
        dentro = ((U[:, :NV] >= U_LO) & (U[:, :NV] <= U_HI)).all(1) & ((U[:, NV:] >= 0) & (U[:, NV:] <= 1)).all(1)
        dentro &= (ret >= 0) & (ret <= RETARDO_MAX)
        lp = -0.5 * (((U[:, :NV] - 0.5) / 0.5) ** 2).sum(1) + np.where(ret == 0, math.log(0.5), math.log(1 / 6))
        return np.where(dentro, lp, -np.inf)

    def reset(self) -> None:
        self.U, self.ret = self._prior(self.n)
        self.lw = np.zeros(self.n)  # log-pesos
        self.LL = np.zeros(self.n)  # log-verosimilitud de todo lo visto
        self.bl = np.zeros(self.n)  # angulo de las ruedas con holgura (el entorno empieza en 0)
        self.h: dict[str, list] = {k: [] for k in ("x", "y", "th", "v", "d", "gear", "x1", "y1", "th1", "v1", "d1")}
        self.acc: list[np.ndarray] = []  # acciones normalizadas enviadas
        self.escala = 2.38 / math.sqrt(NV + NU)
        self.aceptacion = np.nan

    # ------------------------------------------------------------------ fisica
    def fisicos(self, U: np.ndarray) -> dict:
        """Parametros fisicos de cada particula (arrays (n,)); `understeer` siempre 0 (va en la batalla)."""
        veh = self.lo + U[:, :NV] * self.w
        un = U[:, NV:] * self.umax
        return {"L": veh[:, 0], "delta_max": np.radians(veh[:, 1]), "tau_v": veh[:, 2], "tau_delta": veh[:, 3],
                **{k: un[:, i] for i, k in enumerate(UNM)}, "understeer": np.zeros(len(U))}

    def _loglik(self, U: np.ndarray, ret: np.ndarray, bl0: np.ndarray, t0: int) -> tuple[np.ndarray, np.ndarray]:
        """Log-verosimilitud de las transiciones t0..T-1 para cada particula y angulo de holgura al final."""
        h = {k: np.asarray(v[t0:], float) for k, v in self.h.items()}
        T = len(h["x"])
        p = self.fisicos(U)
        col = lambda k: p[k][:, None]  # noqa: E731
        # ordenes efectivas: la enviada hace `retardo` pasos (ceros antes del episodio)
        A = np.concatenate([np.zeros((RETARDO_MAX, 2)), np.asarray(self.acc, float)])
        a = A[RETARDO_MAX + t0 + np.arange(T)[None, :] - ret[:, None]]  # (n, T, 2)
        v_cmd = np.clip(np.where(a[..., 0] >= 0, a[..., 0] * self.v_max, a[..., 0] * self.v_rev), -self.v_rev,
                        self.v_max)
        dl = col("delta_max")
        d_cmd = np.clip(a[..., 1] * D_ABS, -dl, dl)
        db = col("deadband_mps")
        v_cmd = np.where((db > 0) & (np.abs(v_cmd) < db), 0.0, v_cmd)
        # cambio de marcha: mientras se pide el sentido contrario, consigna 0
        want = np.where(v_cmd > V_DEADBAND, 1, np.where(v_cmd < -V_DEADBAND, -1, 0))
        vt = np.where((want != 0) & (want != h["gear"][None]), 0.0, v_cmd)
        sl = col("slope_bias_mps")
        vt = np.where((sl > 0) & (vt != 0.0), vt - sl * np.sin(h["th"])[None], vt)
        a_v = 1.0 - np.exp(-self.dt / np.maximum(col("tau_v"), 1e-6))
        v_p = np.clip(h["v"][None] + (vt - h["v"][None]) * a_v, -self.v_rev, self.v_max)
        tau_d = col("tau_delta") * (1.0 + col("lag_speed_gain") * np.abs(h["v"])[None] / self.v_max)
        a_d = 1.0 - np.exp(-self.dt / np.maximum(tau_d, 1e-6))
        d_p = np.clip(h["d"][None] + (d_cmd - h["d"][None]) * a_d, -dl, dl)
        # holgura con el volante observado (sin holgura, las ruedas siguen al volante)
        b = np.radians(p["backlash_deg"])
        bl = np.asarray(bl0, float).copy()
        d_ef = np.empty((len(U), T))
        for j in range(T):
            dj = h["d1"][j]
            bl = np.where(dj > bl + b, dj - b, np.where(dj < bl - b, dj + b, bl))
            d_ef[:, j] = bl
        v_disp = h["v1"][None] * (1.0 - col("slip_long"))
        x_p = h["x"][None] + v_disp * np.cos(h["th"])[None] * self.dt
        y_p = h["y"][None] + v_disp * np.sin(h["th"])[None] * self.dt
        th_p = h["th"][None] + (v_disp / col("L")) * np.tan(d_ef) * self.dt
        r_th = (h["th1"][None] - th_p + math.pi) % (2 * math.pi) - math.pi
        ll = -0.5 * (((h["x1"][None] - x_p) ** 2 + (h["y1"][None] - y_p) ** 2) / self.sp ** 2
                     + (r_th / self.sth) ** 2 + ((h["v1"][None] - v_p) / self.sv) ** 2
                     + ((h["d1"][None] - d_p) / self.sd) ** 2)
        return ll.sum(1), bl

    # ------------------------------------------------------------------ filtro
    def observar(self, s0: np.ndarray, gear0: int, accion: np.ndarray, s1: np.ndarray) -> None:
        """Transicion: estado (x, y, th, v, delta) y marcha antes de enviar `accion` (normalizada); estado despues."""
        for k, val in zip(("x", "y", "th", "v", "d"), s0):
            self.h[k].append(float(val))
        for k, val in zip(("x1", "y1", "th1", "v1", "d1"), s1):
            self.h[k].append(float(val))
        self.h["gear"].append(int(gear0))
        self.acc.append(np.clip(np.asarray(accion, float), -1.0, 1.0))
        ll, self.bl = self._loglik(self.U, self.ret, self.bl, len(self.acc) - 1)
        self.lw += ll
        self.LL += ll

    def pesos(self) -> np.ndarray:
        w = np.exp(self.lw - self.lw.max())
        return w / w.sum()

    def ess(self) -> float:
        w = self.pesos()
        return float(1.0 / np.sum(w ** 2))

    def rejuvenecer(self) -> None:
        """Si quedan pocas particulas con peso, remuestreo sistematico; despues, barridos de Metropolis-Hastings
        (tantos como quepan en el presupuesto, entre 1 y max_barridos).

        En cada barrido, cada particula propone uno de tres movimientos: paseo aleatorio de los parametros
        continuos encendidos con la covarianza de la nube (60 %), encender o apagar un efecto no modelado (25 %)
        o cambiar el retardo en un paso (15 %)."""
        if not self.acc:
            return
        w = self.pesos()
        media = w @ self.U
        C = (self.U - media).T @ ((self.U - media) * w[:, None]) + 1e-6 * np.eye(NV + NU)
        Lc = np.linalg.cholesky(C)
        if self.ess() < self.n / 2:
            u0 = (self.rng.random() + np.arange(self.n)) / self.n
            idx = np.minimum(np.searchsorted(np.cumsum(w), u0), self.n - 1)
            self.U, self.ret, self.LL, self.bl = self.U[idx], self.ret[idx], self.LL[idx], self.bl[idx]
            self.lw = np.zeros(self.n)
        lp = self._logprior(self.U, self.ret)
        acc = []
        n_b = int(np.clip(self.presupuesto // (self.n * len(self.acc)), 1, self.max_barridos))
        for _ in range(n_b):
            tipo = self.rng.choice(3, self.n, p=[0.6, 0.25, 0.15])
            U2, r2 = self.U.copy(), self.ret.copy()
            # paseo aleatorio (los efectos apagados siguen apagados; salir de (0, 1] se rechaza)
            rw = tipo == 0
            paso = self.escala * self.rng.normal(size=(int(rw.sum()), NV + NU)) @ Lc.T
            paso[:, NV:] *= self.U[rw, NV:] > 0
            U2[rw] += paso
            U2[rw, NV:] = np.where(self.U[rw, NV:] > 0, np.where(U2[rw, NV:] <= 0, -1.0, U2[rw, NV:]), 0.0)
            # encender (uniforme en (0, 1]) o apagar un efecto: la razon de aceptacion es la de verosimilitudes
            tg = np.flatnonzero(tipo == 1)
            j = NV + self.rng.integers(0, NU, len(tg))
            U2[tg, j] = np.where(self.U[tg, j] > 0, 0.0, 1.0 - self.rng.random(len(tg)))
            # retardo +-1
            rr = tipo == 2
            r2[rr] += self.rng.choice([-1, 1], int(rr.sum()))
            lp2 = self._logprior(U2, r2)
            ok = np.isfinite(lp2)
            LL2 = np.full(self.n, -np.inf)
            bl2 = self.bl.copy()
            if ok.any():
                LL2[ok], bl2[ok] = self._loglik(U2[ok], r2[ok], np.zeros(int(ok.sum())), 0)
            a = np.log(self.rng.random(self.n)) < (LL2 + lp2) - (self.LL + lp)
            # el movimiento deja invariante el posterior: el peso de la particula no cambia (su LL si)
            self.U[a], self.ret[a], self.LL[a], self.bl[a], lp[a] = U2[a], r2[a], LL2[a], bl2[a], lp2[a]
            acc.append(a[rw].mean() if rw.any() else np.nan)
        self.aceptacion = float(np.nanmean(acc)) if np.isfinite(acc).any() else np.nan
        if np.isfinite(self.aceptacion):
            self.escala *= 0.7 if self.aceptacion < 0.15 else (1.3 if self.aceptacion > 0.5 else 1.0)
            self.escala = float(np.clip(self.escala, 0.02, 3.0))

    # ------------------------------------------------------------------ estimaciones
    def media_vehiculo(self) -> np.ndarray:
        """Media a posteriori de los 4 parametros del vehiculo, normalizados como mu[3:7] (rango de entrenamiento)."""
        return self.pesos() @ self.U[:, :NV]

    def hipotesis(self, m: int) -> list[dict]:
        """m vehiculos para imaginar: el de maxima probabilidad a posteriori y m - 1 muestras del posterior.
        Cada uno: L, delta_max [rad], tau_v, tau_delta, los campos de UnmodeledDynamics y `holgura` (angulo
        actual de las ruedas con holgura)."""
        lp = self.LL + self._logprior(self.U, self.ret)
        sel = [int(np.argmax(lp))]
        if m > 1:
            sel += self.rng.choice(self.n, m - 1, p=self.pesos()).tolist()
        p = self.fisicos(self.U[sel])
        out = []
        for i, j in enumerate(sel):
            d = {k: float(v[i]) for k, v in p.items()}
            d["delay_steps"] = int(self.ret[j])
            d["holgura"] = float(self.bl[j])
            out.append(d)
        return out
