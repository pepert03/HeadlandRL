import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from headland_rl.classical.hybrid_astar import plan
from headland_rl.envs.params import CropParams, DomainRanges, EpisodeParams, VehicleParams
from headland_rl.envs.randomization import (
    DYNAMICS_KEYS,
    GEOMETRY_KEYS,
    EvalRegime,
    sample_eval_params,
)


def _inside(p: EpisodeParams, key: str, r: DomainRanges) -> bool:
    val = getattr(p.crop if key in GEOMETRY_KEYS else p.vehicle, key)
    lo, hi = getattr(r, key)
    return lo <= val <= hi


def test_regimes_put_the_right_axis_out_of_range():
    rng, r = np.random.default_rng(0), DomainRanges()
    for _ in range(200):
        args = (rng, VehicleParams(), CropParams(), r)
        p = sample_eval_params(EvalRegime.ID, *args)
        assert all(_inside(p, k, r) for k in GEOMETRY_KEYS + DYNAMICS_KEYS)
        p = sample_eval_params(EvalRegime.OOD_GEOMETRY, *args)
        assert all(_inside(p, k, r) for k in DYNAMICS_KEYS)
        assert not all(_inside(p, k, r) for k in GEOMETRY_KEYS)
        p = sample_eval_params(EvalRegime.OOD_DYNAMICS, *args)
        assert all(_inside(p, k, r) for k in GEOMETRY_KEYS)
        assert not all(_inside(p, k, r) for k in DYNAMICS_KEYS)
        p = sample_eval_params(EvalRegime.OOD_JOINT, *args)
        assert not all(_inside(p, k, r) for k in GEOMETRY_KEYS)
        assert not all(_inside(p, k, r) for k in DYNAMICS_KEYS)


def test_nominal_regime_is_the_fixed_scenario():
    p = sample_eval_params(EvalRegime.NOMINAL, np.random.default_rng(0),
                           VehicleParams(), CropParams(), DomainRanges())
    assert p.vehicle == VehicleParams() and p.crop == CropParams()


def test_planner_segment_limit():
    # 1.5 m headland: with unlimited reversing there is a manoeuvre (many segments),
    # with at most 5 segments there is none
    p = EpisodeParams(vehicle=VehicleParams(L=2.0, delta_max_deg=21.8),
                      crop=CropParams(headland_width=1.5))
    poses, _ = plan(p, max_exp=20_000, max_segments=5)
    assert poses is None


def _tiny_library(tmp_path):
    import json
    from dataclasses import asdict

    from headland_rl.envs.geometry import start_pose

    ref = np.load(Path(__file__).resolve().parents[1] / "data/references/reference_A.npy")
    p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams())
    scenario = [{"params": {"vehicle": asdict(p.vehicle), "crop": asdict(p.crop)},
             "start": [float(v) for v in start_pose(p)]}]
    path = tmp_path / "lib.npz"
    np.savez_compressed(path, poses=ref, offsets=np.array([0, len(ref)]),
                        scenarios=np.array(json.dumps(scenario)), meta=np.array(json.dumps({})))
    return path, ref


def test_env_uses_scenario_library(tmp_path):
    from headland_rl.envs.headland_env import HeadlandTurnEnv

    path, ref = _tiny_library(tmp_path)
    env = HeadlandTurnEnv(dr_mode="geometry", scenario_library=str(path), w_ref_progress=1.0)
    env.reset(seed=0)
    assert env._ref_override is not None and np.allclose(env._ref_override, ref)
    assert np.allclose(env._state[:3], ref[0], atol=1e-6)  # starts where the reference begins
    # backplay in the middle of the reversing segment: spawns on the reference and in that gear
    env.set_curriculum(0.5, 1.0)
    env._frontier_p = 1.0
    env.reset(seed=1)
    i = env._ref_idx
    assert 0 < i < len(ref) - 1 and env._gear == env._ref_dir[i]
    # in the evaluation (forced params) the library reference does not apply
    env.reset(seed=2, options={"params": EpisodeParams(vehicle=VehicleParams(L=1.5),
                                                       crop=CropParams())})
    assert env._ref_override is None
