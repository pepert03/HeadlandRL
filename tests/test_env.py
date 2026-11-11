import math
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from headland_rl.envs.headland_env import HeadlandTurnEnv
from headland_rl.envs.randomization import DRMode


def test_reset_step_shapes():
    env = HeadlandTurnEnv(dr_mode="fixed")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (12,)
    for _ in range(5):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert obs.shape == (12,)
        assert isinstance(rew, float)
        assert "success" in info and "collided" in info
        if term or trunc:
            break


def test_privileged_obs_dim():
    env = HeadlandTurnEnv(dr_mode="joint", privileged=True)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (19,)
    assert ((obs[12:] >= 0.0) & (obs[12:] <= 1.0)).all()


def test_dr_modes_change_params():
    seen = set()
    env = HeadlandTurnEnv(dr_mode="joint")
    for s in range(10):
        env.reset(seed=s)
        p = env.get_params()
        seen.add((round(p.crop.row_spacing, 3), round(p.vehicle.L, 3)))
    assert len(seen) > 1, "joint deberia variar params entre episodios"

    env_f = HeadlandTurnEnv(dr_mode="fixed")
    env_f.reset(seed=0)
    p0 = env_f.get_params()
    env_f.reset(seed=999)
    p1 = env_f.get_params()
    assert p0.crop.row_spacing == p1.crop.row_spacing
    assert p0.vehicle.L == p1.vehicle.L


def test_action_clipped_to_episode_delta_max():
    env = HeadlandTurnEnv(dr_mode="fixed")
    env.reset(seed=0)
    d_abs = math.radians(35.0)
    # accion al limite del espacio debe recortarse al delta_max del episodio (26 deg Twizy)
    obs, *_ = env.step([2.0, d_abs])
    assert abs(env._state[4]) <= env.get_params().vehicle.delta_max + 1e-9


def test_collision_in_vines():
    env = HeadlandTurnEnv(dr_mode="fixed")
    env.reset(seed=0)
    # Teletransporte manual a mitad de una fila de vinas (entre calles)
    p = env.get_params()
    env._state[0] = p.crop.row_spacing / 2.0  # entre calle 0 y calle 1
    env._state[1] = -1.0
    _, _, term, _, info = env.step([0.0, 0.0])
    assert info["collided"] and term


def test_footprint_collides_where_point_does_not():
    from headland_rl.envs.geometry import check_collision, check_footprint_collision

    env = HeadlandTurnEnv(dr_mode="fixed")
    env.reset(seed=0)
    p = env.get_params()
    # Eje trasero 0.5 m desplazado del centro de la calle: el punto cabe
    # (holgura 1.0 m) pero el chasis de 1.23 m roza la fila.
    assert not check_collision(0.5, -1.0, p)[0]
    assert check_footprint_collision(0.5, -1.0, math.pi / 2, p)[0]
    assert not check_footprint_collision(0.0, -1.0, math.pi / 2, p)[0]


def test_gear_switch_requires_stop_and_delay():
    env = HeadlandTurnEnv(dr_mode="fixed")
    env.reset(seed=0)
    for _ in range(40):  # coger velocidad hacia delante
        env.step([0.8, 0.0])
    assert env._state[3] > 0.5
    steps_to_reverse = 0
    while env._state[3] >= 0.0:
        _, _, term, _, info = env.step([-0.5, 0.0])
        steps_to_reverse += 1
        assert not term
        assert steps_to_reverse < 200
    # frenar (~1 s) + gear_switch_time (1 s) a dt=0.05
    t_switch = env.get_params().vehicle.gear_switch_time
    assert steps_to_reverse * env.dt > t_switch
    assert info["gear_switches"] == 1


def test_min_gear_time_delays_switch():
    def switch_times(min_gear_time):
        env = HeadlandTurnEnv(dr_mode="fixed", min_gear_time=min_gear_time)
        env.reset(seed=0)

        def until(gear, v):
            n = 0
            while env._gear != gear:
                env.step([v, 0.0])
                n += 1
                assert n < 400
            return n * env.dt

        # al empezar el episodio (parado) puede engranar marcha atras sin esperar el minimo
        first = until(-1, -0.3)
        # justo despues de engranarla, volver a adelante si debe esperar el minimo
        return first, until(1, 0.3)

    (f0, b0), (f5, b5) = switch_times(0.0), switch_times(5.0)
    assert f5 < 5.0 and abs(f5 - f0) < 1e-9
    assert b5 >= 5.0 - 0.1 > b0


def test_steer_rate_mode_limits_steering_speed():
    env = HeadlandTurnEnv(dr_mode="fixed", privileged=True, steer_rate_deg_s=30.0)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (20,) and env.observation_space.shape == (20,)
    assert obs[-1] == 0.0
    hi = env.action_space.high[1]
    for k in range(1, 4):  # volante a tope: solo avanza 30 grados/s
        obs, *_ = env.step([0.2, hi])
        assert math.isclose(obs[-1], math.radians(30.0) * env.dt * k, rel_tol=1e-5)
    for _ in range(3):  # accion 0: mantiene la orden
        obs2, *_ = env.step([0.2, 0.0])
    assert math.isclose(obs2[-1], obs[-1], rel_tol=1e-6)
    for _ in range(100):  # nunca pasa del giro maximo del vehiculo
        obs3, *_ = env.step([0.0, hi])
    assert obs3[-1] <= env.params.vehicle.delta_max + 1e-6


def test_ref_progress_counts_reverse_segment():
    import numpy as np

    ref = np.load(Path(__file__).resolve().parents[1] / "data/references/reference_A.npy")
    env = HeadlandTurnEnv(dr_mode="fixed", reference_poses=ref, w_ref_progress=1.0)
    env.reset(seed=0)
    assert (env._ref_dir == -1).any(), "la referencia A tiene un tramo marcha atras"
    total, rev = 0.0, 0.0
    for i, pose in enumerate(ref[1:], start=1):
        env._state[:3] = pose
        p = env._ref_progress()
        total += p
        if env._ref_dir[i - 1] < 0:
            rev += p
    assert rev > 0.5  # el tramo atras suma, no resta
    assert abs(total - (len(ref) - 1) * env._ref_ds) < 0.5


def test_normalized_actions_mapping():
    from headland_rl.envs.wrappers import NormalizedActions

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="fixed"))
    veh = env.unwrapped.fixed_vehicle
    assert np.allclose(env.action([1.0, 0.0]), [veh.v_max, 0.0])
    assert np.allclose(env.action([-1.0, 0.0]), [-veh.v_rev_max, 0.0])
    assert np.allclose(env.action([0.0, 1.0]), [0.0, math.radians(35.0)])
    obs, _ = env.reset(seed=0)
    obs, *_ = env.step(env.action_space.sample())
    assert obs.shape == (12,)


def test_ref_planes_replace_library_guide():
    """Con ref_planes, el camino guia de cada escenario es su plan con margen (si lo hay)."""
    import pytest

    root = Path(__file__).resolve().parents[1]
    lib, planes = root / "data/libraries/joint_v1.npz", root / "data/libraries/joint_v1_planes.npz"
    if not (lib.exists() and planes.exists()):
        pytest.skip("faltan la biblioteca o sus planes con margen")
    d = np.load(planes)
    off = d["offsets"]
    env = HeadlandTurnEnv(dr_mode="joint", privileged=True, scenario_library=str(lib), ref_planes=str(planes))
    base = HeadlandTurnEnv(dr_mode="joint", privileged=True, scenario_library=str(lib))
    seen_plan = False
    for seed in range(20):
        env.reset(seed=seed)
        base.reset(seed=seed)
        i = env._scenario_idx
        assert i == base._scenario_idx
        if off[i + 1] - off[i] > 1:
            np.testing.assert_allclose(env._ref_override, d["poses"][off[i]:off[i + 1]])
            # el plan empieza donde empieza el episodio
            np.testing.assert_allclose(env._ref_override[0, :2], env._state[:2], atol=1e-4)
            seen_plan = True
        else:
            np.testing.assert_allclose(env._ref_override, base._ref_override)
    assert seen_plan
