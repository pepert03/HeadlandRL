"""Correccion con base aprendida (experimento 16, parte B): la fisica mas lo que la fisica no explica.

Lo que el vehiculo mas probable del filtro NO explica de cada paso se escribe como cinco residuos:
  r_v, r_d            respuesta de la velocidad y del volante (lo observado menos lo que predice la fisica)
  r_long, r_lat, r_th desplazamiento a lo largo y de lado (en el marco del vehiculo) y giro
Cada residuo es una combinacion lineal de unas funciones del estado: las 7 escritas a mano de FiltroVehiculo.residuo
(solo para el desplazamiento y el giro) mas las que da una red pequena entrenada antes de conducir. Mientras se
conduce solo se ajustan los coeficientes, con una regresion lineal bayesiana en forma cerrada, igual que hoy; de
ella salen la media y la incertidumbre (ALPaCA: Harrison, Sharma y Pavone, 2018).

Cuatro regresiones independientes:
  posicion (r_long y r_lat juntas: comparten la deriva), rumbo, velocidad y volante.
Sin red (Base.solo_mano) la de posicion y la de rumbo son exactamente FiltroVehiculo._residuo_post.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_rollout"))
from identificador import PRIOR_POS, PRIOR_RUMBO  # noqa: E402
from simulador import D_ABS  # noqa: E402

N_ZA, N_ZK = 7, 4  # entradas de la red de actuadores y de la de cinematica
REG = ("pos", "rumbo", "v", "d")
SIGMA0 = {"pos": 0.006, "rumbo": 0.0015, "v": 0.015, "d": 0.015}  # tolerancias del filtro por paso


def z_act(v0, d0, vf, df, vt, dcmd, gear, vn: float) -> np.ndarray:
    """Entradas de la respuesta de los actuadores: estado antes del paso, lo que predice la fisica y la orden."""
    return np.stack([v0 / vn, d0 / D_ABS, vf / vn, df / D_ABS, (vt - v0) / vn, (dcmd - d0) / D_ABS,
                     np.asarray(gear, float) + 0.0 * v0], -1)


def z_cin(v1, d_ef, th, vn: float) -> np.ndarray:
    """Entradas del desplazamiento y el giro: velocidad y ruedas con las que se mueve, y rumbo."""
    return np.stack([v1 / vn, np.tan(d_ef), np.sin(th), np.cos(th)], -1)


class Base:
    """Funciones base (a mano + red) y regresion bayesiana de los coeficientes."""

    def __init__(self, dt: float, vn: float, pesos: dict | None = None):
        self.dt, self.vn = float(dt), float(vn)
        p = pesos or {}
        self.red_k = [np.asarray(p[k], float) for k in ("K1", "k1", "K2", "k2")] if "K1" in p else None
        self.red_a = [np.asarray(p[k], float) for k in ("A1", "a1", "A2", "a2")] if "A1" in p else None
        self.kk = self.red_k[2].shape[1] if self.red_k else 0
        self.ka = self.red_a[2].shape[1] if self.red_a else 0
        self.sigma = {r: float(p.get(f"sigma_{r}", SIGMA0[r])) for r in REG}
        # precision a priori de cada coeficiente: las de las funciones a mano son las de hoy
        self.prior = {
            "pos": np.concatenate([1.0 / PRIOR_POS ** 2, np.asarray(p.get("prior_pos", np.zeros(0)), float)]),
            "rumbo": np.concatenate([1.0 / PRIOR_RUMBO ** 2, np.asarray(p.get("prior_rumbo", np.zeros(0)), float)]),
            "v": np.asarray(p.get("prior_v", np.zeros(0)), float),
            "d": np.asarray(p.get("prior_d", np.zeros(0)), float)}
        assert len(self.prior["pos"]) == 4 + 2 * self.kk and len(self.prior["rumbo"]) == 3 + self.kk
        assert len(self.prior["v"]) == len(self.prior["d"]) == ((N_ZA + self.ka) if self.red_a else 0)

    @classmethod
    def solo_mano(cls, dt: float, vn: float) -> "Base":
        return cls(dt, vn, None)

    @classmethod
    def cargar(cls, path: str | Path, dt: float, vn: float, cin: bool = True) -> "Base":
        """cin=False (experimento 18): solo la parte de los actuadores. El desplazamiento y el giro quedan con las
        funciones a mano, su tolerancia y sus distribuciones a priori, es decir, exactamente la correccion de hoy."""
        fuera = () if cin else ("K1", "k1", "K2", "k2", "prior_pos", "prior_rumbo", "sigma_pos", "sigma_rumbo")
        with np.load(path) as f:
            return cls(dt, vn, {k: f[k] for k in f.files if k not in fuera})

    # ------------------------------------------------------------------ funciones base
    @staticmethod
    def _red(z: np.ndarray, W) -> np.ndarray:
        return np.tanh(np.tanh(z @ W[0] + W[1]) @ W[2] + W[3])

    def f_cin(self, zk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Funciones de r_long, r_lat y r_th para cada fila de zk: (N, 4 + 2k), (N, 4 + 2k) y (N, 3 + k)."""
        v = zk[..., 0] * self.vn
        av, s, c, tg, z = np.abs(v), zk[..., 2], zk[..., 3], zk[..., 1], np.zeros_like(v)
        dt = self.dt
        lon = [dt * v, z, dt * av * c, dt * av * s]
        lat = [z, dt * v, -dt * av * s, dt * av * c]
        rum = [dt * v, dt * v * tg, dt * av]
        if self.kk:
            # las de la red van multiplicadas por lo recorrido en el paso: parado no hay nada que corregir
            f = (dt * v)[..., None] * self._red(zk, self.red_k)
            cero = np.zeros_like(f)
            return (np.concatenate([np.stack(lon, -1), f, cero], -1), np.concatenate([np.stack(lat, -1), cero, f], -1),
                    np.concatenate([np.stack(rum, -1), f], -1))
        return np.stack(lon, -1), np.stack(lat, -1), np.stack(rum, -1)

    def f_act(self, za: np.ndarray) -> np.ndarray | None:
        """Funciones de r_v y r_d: (N, 7 + k), las entradas tal cual y las de la red. None sin red de actuadores."""
        if not self.red_a:
            return None
        return np.concatenate([za, self._red(za, self.red_a)], -1)

    # ------------------------------------------------------------------ regresion
    def posterior(self, za: np.ndarray | None, zk: np.ndarray | None, Y: np.ndarray | None,
                  var_extra: dict | None = None) -> dict:
        """Con T pasos vistos (za (T, 7), zk (T, 4), Y (T, 5) = r_v, r_d, r_long, r_lat, r_th): media y matriz de
        precision de los coeficientes de cada regresion. Sin pasos (None), la distribucion a priori.
        var_extra: varianza que se suma a la tolerancia de cada regresion, {regresion: varianza}. Es la del ruido
        de los sensores (ver varianza_del_ruido): sin ella, con sensores reales la regresion ajusta el ruido."""
        out = {}
        sig2 = {r: self.sigma[r] ** 2 + float((var_extra or {}).get(r, 0.0)) for r in REG}
        T = 0 if Y is None else len(Y)
        if T:
            lon, lat, rum = self.f_cin(zk)
            fa = self.f_act(za)
            datos = {"pos": (np.concatenate([lon, lat]), np.concatenate([Y[:, 2], Y[:, 3]])), "rumbo": (rum, Y[:, 4]),
                     "v": (fa, Y[:, 0]), "d": (fa, Y[:, 1])}
        for r in REG:
            A = np.diag(self.prior[r])
            w = np.zeros(len(A))
            if T and len(A):
                X, y = datos[r]
                A = X.T @ X / sig2[r] + A
                w = np.linalg.solve(A, X.T @ y / sig2[r])
            out[r] = (w, A)
        return out

    def muestras(self, post: dict, m: int, rng: np.random.Generator | None = None) -> dict:
        """Coeficientes para m vehiculos imaginados, {regresion: (m, p)}: la fila 0 es la media; las demas, muestras
        de la distribucion a posteriori (la media otra vez si no se da `rng`)."""
        out = {}
        for r in REG:
            w, A = post[r]
            W = np.tile(w, (m, 1))
            if rng is not None and m > 1 and len(w):
                W[1:] += np.linalg.solve(np.linalg.cholesky(A).T, rng.normal(size=(m - 1, len(w))).T).T
            out[r] = W
        return out

    def gancho(self, W: dict) -> "Gancho":
        return Gancho(self, W)


class Gancho:
    """Aplica la correccion dentro de SimLote, con unos coeficientes por copia (W: {regresion: (K, p)})."""

    def __init__(self, base: Base, W: dict):
        self.b, self.W = base, W

    def actuadores(self, sim, v, d, v_t, d_cmd, a_d):
        b = self.b
        if not b.red_a:
            return v, d
        f = b.f_act(z_act(sim.v, sim.d, v, d, v_t, d_cmd, sim.gear, b.vn))
        v = v + (f * self.W["v"]).sum(1)
        d = d + (f * self.W["d"]).sum(1)
        return (np.minimum(np.maximum(v, -sim.v_rev), sim.v_max), np.minimum(np.maximum(d, -sim.d_lim), sim.d_lim))

    def cinematica(self, sim, x, y, th, v, d_eff, cth, sth):
        lon, lat, rum = self.b.f_cin(z_cin(v, d_eff, sim.th, self.b.vn))
        rl, rt = (lon * self.W["pos"]).sum(1), (lat * self.W["pos"]).sum(1)
        return x + rl * cth - rt * sth, y + rl * sth + rt * cth, th + (rum * self.W["rumbo"]).sum(1)


def varianza_del_ruido(pf) -> dict:
    """Lo que el ruido de los sensores anade a la tolerancia de cada regresion: la del filtro (que ya lo incluye,
    FiltroVehiculo(ruido=...)) menos la que tiene sin ruido."""
    return {"pos": max(pf.sp ** 2 - SIGMA0["pos"] ** 2, 0.0), "rumbo": max(pf.sth ** 2 - SIGMA0["rumbo"] ** 2, 0.0),
            "v": max(pf.sv ** 2 - SIGMA0["v"] ** 2, 0.0), "d": max(pf.sd ** 2 - SIGMA0["d"] ** 2, 0.0)}


def residuos_del_filtro(pf) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(za, zk, Y) de todo lo visto en el episodio, respecto al vehiculo mas probable del filtro. None sin pasos."""
    if not pf.acc:
        return None
    j = int(np.argmax(pf.LL + pf._logprior(pf.U, pf.ret)))
    r = pf._loglik(pf.U[j:j + 1], pf.ret[j:j + 1], np.zeros(1), 0, residuos=True)
    c, s = np.cos(r["th"]), np.sin(r["th"])
    rx, ry = r["rx"][0], r["ry"][0]
    Y = np.stack([r["v"] - r["v_p"][0], r["d1"] - r["d_p"][0], rx * c + ry * s, -rx * s + ry * c, r["rth"][0]], 1)
    za = z_act(r["v0"], r["d0"], r["v_p"][0], r["d_p"][0], r["vt"][0], r["d_cmd"][0], r["gear"], pf.v_max)
    zk = z_cin(r["v"], r["d"][0], r["th"], pf.v_max)
    return za, zk, Y

