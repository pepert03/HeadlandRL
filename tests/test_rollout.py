"""El simulador interno del rollout (experiments/10_rollout) reproduce el entorno paso a paso."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402
from simulador import CHOQUE, EXITO, VIVO, Actores, SimLote  # noqa: E402


def _acciones(rng, n):
    """Ordenes suaves por tramos, con marcha atras, para recorrer la cabecera y chocar a veces."""
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


@pytest.mark.parametrize("seed", range(8))
def test_simlote_reproduce_el_entorno(seed):
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    # unos pasos antes de copiar el estado, para no partir siempre del reposo
    for a in _acciones(rng, 7):
        env.step(a)
    sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
    base._min_row_dist = math.inf  # la holgura del simulador cuenta desde que se copia el estado
    for a in _acciones(rng, 400):
        assert np.allclose(sim.obs()[0], base._get_obs()[:12], atol=1e-5)
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (3, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (st, base._state)
        assert sim.gear[0] == base._gear and sim.nsw[0] == base._n_switches
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.fila[0], info["min_row_dist"], abs_tol=1e-9)
        fin = sim.fin[0]
        assert (fin == EXITO) == bool(info["success"])
        assert (fin == CHOQUE) == bool(info["collided"])
        if term or trunc:
            assert fin != VIVO
            break
        assert fin == VIVO


@pytest.mark.parametrize("seed", range(8))
def test_simlote_con_dinamica_no_modelada(seed):
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(100 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8)
    if seed == 0:  # todas a la vez
        un = UnmodeledDynamics(slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
                               lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    enviadas = []
    for a in _acciones(rng, 9):
        env.step(a)
        enviadas.append(a)
    sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(2, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(2, float(v)) for k, v in un.as_dict().items()}, ordenes=np.array(enviadas[-3:]),
               holgura=base._bl_delta)
    for a in _acciones(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (2, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (un, st, base._state)
        assert (sim.fin[0] == CHOQUE) == bool(info["collided"])
        if term or trunc:
            break


def test_actores_como_ppo_predict():
    from stable_baselines3 import PPO

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1))
    ms = [PPO("MlpPolicy", env, policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.0}, use_sde=True,
              seed=s, device="cpu") for s in range(3)]
    act = Actores(ms)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (5, 19)).astype(np.float32) * 3
    for j, m in enumerate(ms):
        ref = m.predict(obs, deterministic=True)[0]
        got = act(obs.astype(np.float64), np.full(5, j))
        assert np.allclose(got, ref, atol=1e-5)
