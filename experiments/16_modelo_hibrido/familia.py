"""Familia de perturbaciones de ENTRENAMIENTO de la base aprendida (experimento 16, parte B) y generador de datos.

La base se entrena sin etiquetas: solo tiene que predecir lo que la fisica no explica del paso siguiente. Para eso
hacen falta vehiculos que se aparten de la fisica de muchas maneras. Esta familia las genera al azar. A proposito
NO contiene los efectos de la dinamica reservada del examen tal como estan escritos alli (volante con velocidad
limitada, tope de giro mas corto a un lado, ruedas descentradas, deriva en una direccion fija, sacudidas del
rumbo): con ellos se mide despues si lo aprendido vale para algo que no ha visto.

Cada copia del simulador lleva su propia perturbacion (cada efecto activo con probabilidad p, al menos uno):
  volante    ganancia de la orden, respuesta mas rapida o lenta al alejarse del centro que al volver, friccion
             (no se mueve si la orden esta muy cerca) y orden no lineal
  velocidad  ganancia distinta hacia delante y hacia atras, y acelerar distinto de frenar
  movimiento deslizamiento lateral con la curvatura, curvatura distinta a cada lado, tiron del rumbo con el cuadrado
             de la velocidad, avance que depende del rumbo (pendiente lateral), avance distinto hacia delante y hacia
             atras, y ruido por paso

  uv run python experiments/16_modelo_hibrido/familia.py --escenarios 400 --copias 64 --out runs/modelo16/datos.npz
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from base import z_act, z_cin  # noqa: E402
from simulador import D_ABS, VIVO, Actores, SimLote  # noqa: E402

N_EF = 12


class Familia:
    """Gancho de SimLote: aplica la perturbacion de cada copia y, si se pide, anota entradas y residuos."""

    def __init__(self, k: int, rng: np.random.Generator, vn: float, p: float = 0.4, nivel: float = 1.0,
                 registrar: bool = True):
        on = rng.random((k, N_EF)) < p
        sin = ~on.any(1)
        on[sin, rng.integers(0, N_EF, int(sin.sum()))] = True
        u = lambda j, lo, hi: np.where(on[:, j], rng.uniform(lo, hi, k), 0.0) * nivel  # noqa: E731
        e = lambda j: np.where(on[:, j], rng.uniform(0.5, 1.5, k), 1.0)  # noqa: E731
        self.g_d, self.kd_out, self.kd_in = u(0, -0.2, 0.2), e(1), e(1)
        self.q_d, self.c_d = u(2, 0.0, math.radians(1.5)), u(3, -0.15, 0.15)
        self.g_vf, self.g_vr, self.kv_ac, self.kv_fr = u(4, -0.15, 0.15), u(4, -0.15, 0.15), e(5), e(5)
        self.beta, self.gam_i, self.gam_d = u(6, -0.15, 0.15), u(7, -0.15, 0.15), u(7, -0.15, 0.15)
        self.e2, self.s_c, self.th0 = u(8, -0.06, 0.06), u(9, 0.0, 0.15), rng.uniform(0, 2 * math.pi, k)
        self.a_f, self.a_r = u(10, -0.15, 0.15), u(10, -0.15, 0.15)
        self.n_p, self.n_th = u(11, 0.0, 0.003), u(11, 0.0, math.radians(0.1))
        self.rng, self.vn, self.k = rng, vn, k
        self.reg = {"za": [], "zk": [], "Y": [], "vivo": []} if registrar else None

    def _respuesta(self, sim, v_t, d_cmd, a_d):
        """Velocidad y volante tras el paso, con la perturbacion de cada copia."""
        v0, d0 = sim.v, sim.d
        cmd = d_cmd * (1.0 + self.g_d) * (1.0 + self.c_d * np.abs(d_cmd) / D_ABS)
        a = 1.0 - (1.0 - a_d) ** np.where(np.abs(cmd) > np.abs(d0), self.kd_out, self.kd_in)
        d_a = np.where(np.abs(cmd - d0) < self.q_d, d0, d0 + (cmd - d0) * a)
        d_a = np.minimum(np.maximum(d_a, -sim.d_lim), sim.d_lim)
        tgt = v_t * (1.0 + np.where(v_t >= 0, self.g_vf, self.g_vr))
        a = 1.0 - (1.0 - sim.a_v) ** np.where(np.abs(tgt) > np.abs(v0), self.kv_ac, self.kv_fr)
        v_a = np.minimum(np.maximum(v0 + (tgt - v0) * a, -sim.v_rev), sim.v_max)
        return v_a, d_a

    def actuadores(self, sim, v, d, v_t, d_cmd, a_d):
        v0, d0 = sim.v, sim.d
        v_a, d_a = self._respuesta(sim, v_t, d_cmd, a_d)
        if self.reg is not None:
            self.reg["za"].append(z_act(v0, d0, v, d, v_t, d_cmd, sim.gear, self.vn))
            self._ra = (v_a - v, d_a - d)
        return v_a, d_a

    def cinematica(self, sim, x, y, th, v, d_eff, cth, sth):
        dt, tg = sim.dt, np.tan(d_eff)
        z = self.rng.normal(size=(3, self.k))
        r_th = np.where(tg > 0, self.gam_i, self.gam_d) * (th - sim.th) + self.e2 * v * np.abs(v) * dt + self.n_th * z[0]
        r_lat = self.beta * v * tg * dt + self.n_p * z[1]
        r_lon = (self.s_c * np.cos(sim.th - self.th0) + np.where(v >= 0, self.a_f, self.a_r)) * v * dt + self.n_p * z[2]
        if self.reg is not None:
            self.reg["zk"].append(z_cin(v, d_eff, sim.th, self.vn))
            self.reg["Y"].append(np.stack([self._ra[0], self._ra[1], r_lon, r_lat, r_th], -1))
            self.reg["vivo"].append(sim.fin == VIVO)
        return x + r_lon * cth - r_lat * sth, y + r_lon * sth + r_lat * cth, th + r_th

    def datos(self) -> dict:
        """{za (K, T, 7), zk (K, T, 4), Y (K, T, 5), M (K, T)}: lo anotado, una fila por copia."""
        return {"za": np.stack(self.reg["za"], 1), "zk": np.stack(self.reg["zk"], 1), "Y": np.stack(self.reg["Y"], 1),
                "M": np.stack(self.reg["vivo"], 1)}


class FamiliaTopes(Familia):
    """La familia de entrenamiento mas efectos de tipo TOPE (experimento 18), que la primera no tenia: lo que mas
    maniobras costaba con la dinamica reservada era justo lo que la base no habia visto de ninguna forma.
      tope de giro   cada lado del volante llega hasta un 30 % menos, por separado
      giro lento     el actuador del volante no pasa de una velocidad (12-60 grados/s)
      tope de marcha la velocidad maxima queda hasta un 20 % por debajo, distinta hacia delante y hacia atras
    Ojo: los dos primeros son del mismo tipo que dos de los efectos reservados del examen (tope mas corto a un lado y
    volante con velocidad limitada), con otros rangos. Con esta familia la base YA HA VISTO ese tipo de efecto: lo
    que mida con la dinamica reservada deja de ser "algo que no ha visto" en la parte del volante."""

    def __init__(self, k: int, rng: np.random.Generator, vn: float, p: float = 0.4, nivel: float = 1.0,
                 registrar: bool = True):
        super().__init__(k, rng, vn, p, nivel, registrar)
        on = rng.random((k, 3)) < p
        self.lim_i = np.where(on[:, 0], rng.uniform(0.0, 0.3, k), 0.0) * nivel
        self.lim_d = np.where(on[:, 0], rng.uniform(0.0, 0.3, k), 0.0) * nivel
        self.rate = np.where(on[:, 1], np.radians(rng.uniform(12.0, 60.0, k)), np.inf)
        self.top_f = np.where(on[:, 2], rng.uniform(0.0, 0.2, k), 0.0) * nivel
        self.top_r = np.where(on[:, 2], rng.uniform(0.0, 0.2, k), 0.0) * nivel

    def _respuesta(self, sim, v_t, d_cmd, a_d):
        v_a, d_a = super()._respuesta(sim, v_t, d_cmd, a_d)
        top = self.rate * sim.dt
        d_a = np.minimum(np.maximum(d_a, sim.d - top), sim.d + top)
        d_a = np.minimum(np.maximum(d_a, -sim.d_lim * (1.0 - self.lim_d)), sim.d_lim * (1.0 - self.lim_i))
        v_a = np.minimum(np.maximum(v_a, -sim.v_rev * (1.0 - self.top_r)), sim.v_max * (1.0 - self.top_f))
        return v_a, d_a


class Reservada(Familia):
    """La dinamica RESERVADA del examen como gancho, con las mismas formulas que SimLote con `rv`
    (tests/test_modelo_hibrido.py), anotando entradas y residuos. Solo para MEDIR como predice la base lo que no
    ha visto (predecir.py); nunca para entrenar."""

    def __init__(self, k: int, rng: np.random.Generator, vn: float, nivel: float = 1.0, registrar: bool = True,
                 fijas: list | None = None):
        from headland_rl.envs.reservada import sample_reserved

        rs = fijas or [sample_reserved(rng, nivel) for _ in range(k)]
        g = lambda c: np.array([getattr(r, c) for r in rs], float)  # noqa: E731
        self.rate, self.asym = np.radians(g("steer_rate_deg_s")), g("steer_asym")
        self.off, self.gain = np.radians(g("steer_offset_deg")), 1.0 + g("speed_gain")
        ang = np.radians(g("drift_dir_deg"))
        self.drx, self.dry, self.yaw = g("drift_mps") * np.cos(ang), g("drift_mps") * np.sin(ang), np.radians(g("yaw_noise_dps"))
        self.rng, self.vn, self.k = rng, vn, k
        self.reg = {"za": [], "zk": [], "Y": [], "vivo": []} if registrar else None

    def actuadores(self, sim, v, d, v_t, d_cmd, a_d):
        top = self.rate * sim.dt
        d_a = np.where(top > 0, np.minimum(np.maximum(d, sim.d - top), sim.d + top), d)
        d_a = np.minimum(np.maximum(d_a, -sim.d_lim * (1.0 + np.minimum(self.asym, 0.0))),
                         sim.d_lim * (1.0 - np.maximum(self.asym, 0.0)))
        if self.reg is not None:
            self.reg["za"].append(z_act(sim.v, sim.d, v, d, v_t, d_cmd, sim.gear, self.vn))
            self._ra = (np.zeros_like(v), d_a - d)
        return v, d_a

    def cinematica(self, sim, x, y, th, v, d_eff, cth, sth):
        dt = sim.dt
        v_disp = v * sim._k_slip * self.gain
        kk = np.abs(v) / sim.v_max
        x2 = sim.x + v_disp * cth * dt + self.drx * kk * dt
        y2 = sim.y + v_disp * sth * dt + self.dry * kk * dt
        th2 = sim.th + (v_disp / sim.L) * np.tan(d_eff + self.off) * sim._k_sub * dt
        if (self.yaw > 0).any():
            th2 = th2 + self.yaw * kk * dt * self.rng.normal(size=self.k)
        if self.reg is not None:
            self.reg["zk"].append(z_cin(v, d_eff, sim.th, self.vn))
            dx, dy = x2 - x, y2 - y
            self.reg["Y"].append(np.stack([self._ra[0], self._ra[1], dx * cth + dy * sth, -dx * sth + dy * cth,
                                           th2 - th], -1))
            self.reg["vivo"].append(sim.fin == VIVO)
        return x2, y2, th2


def generar(n_esc: int, copias: int, pasos: int, semilla: int, modelos: list, nivel_un: float = 0.5,
            sigma_ruido: float = 0.25, gancho=None) -> dict:
    """Conduce `copias` vehiculos perturbados en cada uno de `n_esc` escenarios con las politicas dadas (mas ruido
    por bloques, para variar lo que se visita) y devuelve entradas y residuos de cada copia. `gancho`: la clase de
    perturbaciones (por defecto, la familia de entrenamiento)."""
    from headland_rl.envs.headland_env import HeadlandTurnEnv
    from headland_rl.envs.unmodeled import NAMES, sample_unmodeled
    from headland_rl.envs.wrappers import NormalizedActions

    rng = np.random.default_rng(semilla)
    act = Actores(modelos)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    out = {k: [] for k in ("za", "zk", "Y", "M")}
    K = copias
    for e in range(n_esc):
        obs, _ = env.reset(seed=semilla * 100_000 + e)
        fv = b.fixed_vehicle
        sim = SimLote(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time, (fv.v_max, fv.v_rev_max))
        uns = [sample_unmodeled(rng, nivel_un).as_dict() for _ in range(K)]
        fam = (gancho or Familia)(K, rng, fv.v_max)
        sim.gancho = fam
        sim.cargar(K, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches,
                   un={c: np.array([float(u[c]) for u in uns]) for c in NAMES})
        idx = rng.integers(0, len(modelos), K)
        ruido = np.repeat(rng.normal(0.0, sigma_ruido, (K, pasos // 10 + 1, 2)), 10, axis=1)[:, :pasos]
        ruido *= rng.random((K, 1, 1)) < 0.7  # tres de cada diez copias, sin ruido
        o = np.empty((K, obs.shape[0]))
        o[:, 12:] = obs[12:]
        for t in range(pasos):
            sim.obs(out=o)
            sim.paso(np.clip(act(o, idx) + ruido[:, t], -1.0, 1.0))
        if not fam.reg["Y"]:
            continue
        d = fam.datos()
        falta = pasos - d["M"].shape[1]  # el simulador deja de avanzar cuando acaban todas las copias
        if falta > 0:
            d = {k: np.concatenate([v, np.zeros((K, falta) + v.shape[2:], v.dtype)], 1) for k, v in d.items()}
        bien = d["M"].sum(1) >= 60
        for k in out:
            out[k].append(d[k][bien].astype(np.float32 if k != "M" else bool))
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    from stable_baselines3 import PPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--escenarios", type=int, default=400)
    ap.add_argument("--copias", type=int, default=64)
    ap.add_argument("--pasos", type=int, default=250)
    ap.add_argument("--semilla", type=int, default=16)
    ap.add_argument("--politicas", default="runs/E_pert/seed_{k}/best_model.zip")
    ap.add_argument("--out", default="runs/modelo16/datos.npz")
    ap.add_argument("--topes", action="store_true", help="familia con efectos de tipo tope (experimento 18)")
    args = ap.parse_args()
    modelos = [PPO.load(ROOT / args.politicas.format(k=k), device="cpu") for k in range(10)
               if (ROOT / args.politicas.format(k=k)).exists()]
    d = generar(args.escenarios, args.copias, args.pasos, args.semilla, modelos,
                gancho=FamiliaTopes if args.topes else None)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **d)
    Y = d["Y"][d["M"]]
    print(f"{len(d['M'])} vehiculos, {int(d['M'].sum())} pasos; desviacion tipica de los residuos "
          f"(v, volante, largo, lado, rumbo): {np.array2string(Y.std(0), precision=4)} -> {out}")


if __name__ == "__main__":
    main()
