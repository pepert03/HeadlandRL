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


@pytest.mark.parametrize("seed", range(4))
def test_simlote_vehiculo_por_fila(seed):
    """Con un vehiculo por fila, la fila del vehiculo real reproduce el entorno aunque el de `params` sea otro."""
    from headland_rl.envs.params import EpisodeParams
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(200 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    enviadas = []
    for a in _acciones(rng, 9):
        env.step(a)
        enviadas.append(a)
    v = base.params.vehicle
    veh = {"L": np.array([1.2, v.L, 2.3]), "delta_max": np.array([0.3, v.delta_max, 0.6]),
           "tau_v": np.array([0.8, v.tau_v, 0.1]), "tau_delta": np.array([0.2, v.tau_delta, 1.1])}
    sim = SimLote(EpisodeParams(crop=base.params.crop), base.dt, base.max_steps, base._cur_pos, base._cur_ang,
                  base.min_gear_time, (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(3, float(x)) for k, x in un.as_dict().items()}, ordenes=np.array(enviadas[-3:]),
               holgura=base._bl_delta, veh=veh)
    base._min_row_dist = math.inf
    distinto = False
    for a in _acciones(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (3, 1)))
        st = np.array([sim.x[1], sim.y[1], sim.th[1], sim.v[1], sim.d[1]])
        assert np.allclose(st, base._state, atol=1e-9), (st, base._state)
        assert (sim.fin[1] == CHOQUE) == bool(info["collided"])
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.fila[1], info["min_row_dist"], abs_tol=1e-9)
        distinto |= not np.isclose(sim.x[0], sim.x[1])
        if term or trunc:
            break
    assert distinto


@pytest.mark.parametrize("seed", range(4))
def test_filtro_verosimilitud_exacta(seed):
    """El filtro predice exactamente el entorno con el vehiculo real (batalla efectiva, con el subviraje)."""
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled
    from identificador import NV, UNM, VEH, FiltroVehiculo

    rng = np.random.default_rng(300 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    if seed == 1:  # todas a la vez
        un = UnmodeledDynamics(slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
                               lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    pf = FiltroVehiculo(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=64)
    v = base.params.vehicle
    real = np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta])
    pf.U[0, :NV] = (real - pf.lo) / pf.w
    pf.U[0, NV:] = np.array([getattr(un, k) for k in UNM]) / pf.umax
    pf.ret[0] = un.delay_steps
    assert len(VEH) == NV
    pasos = 0
    for a in _acciones(rng, 300):
        s0, g0 = base._state.copy(), base._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observar(s0, g0, a, base._state.copy())
        pasos += 1
        if term or trunc:
            break
    assert pf.LL[0] > -1e-9 and np.max(pf.LL[1:]) < pf.LL[0]
    LL, bl = pf._loglik(pf.U, pf.ret, np.zeros(pf.n), 0)  # toda la historia de una vez = paso a paso
    assert np.allclose(LL, pf.LL, rtol=1e-9, atol=1e-6)
    if un.backlash_deg > 0:
        assert math.isclose(bl[0], base._bl_delta, abs_tol=1e-12)


ALUMNO = ROOT / "runs/F_pert/seed_0/student_best.pt"


@pytest.mark.skipif(not ALUMNO.exists(), reason="sin el alumno F_pert entrenado")
@pytest.mark.parametrize("m", [1, 7, 14])
def test_recuperacion_imaginada_igual_que_ejecutada(m, monkeypatch):
    """Con el vehiculo real y sin dinamica no modelada, lo que se imagina para una maniobra de recuperacion seguida
    de una politica es lo que ocurre al ejecutarla (sin replanificar)."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)  # rutas relativas, como en los scripts (la especificacion se separa por ':')
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:oraculo=1:recup=1")
    b = env.unwrapped
    v, d, T = rollout.MANIOBRAS[m]
    obs, _ = env.reset(seed=11)
    pol._reset()
    H = b.max_steps
    _, _, sim = pol._simular(pol._mu(obs), [("rec", (m, 0))], np.array([0]), np.zeros((1, H, 2)), None, H,
                             np.array([[v, d]]), np.array([T]), devolver_sim=True)
    reset = pol._reset

    def reset_y_fijar():  # la maniobra m y despues la politica propia, sin replanificar
        reset()
        pol.choice, pol.rec_sel, pol.t_rec = ("recc", 0), (v, d, T, 0), 0

    pol._reset, pol._planificar = reset_y_fijar, (lambda obs: None)
    obs, _ = env.reset(seed=11)
    fin = None
    for _ in range(H):
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            fin = 1 if info["success"] else (2 if info["collided"] else 3)
            break
    assert pol.pasos_recup == min(T, b._steps)
    assert sim.fin[0] == fin and sim.n[0] == b._steps
    st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
    assert np.allclose(st, b._state, atol=1e-3), (st, b._state)
