"""Paso F: el historial de entrenamiento debe ser el mismo que vera el alumno."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from headland_rl.adaptation import BASE_DIM, PRIV_DIM, ROW_DIM, Student, StudentPolicy  # noqa: E402
from headland_rl.config import build_env, load_config  # noqa: E402
from train_F import Dataset  # noqa: E402

H = 8


def _env():
    cfg = load_config(str(ROOT / "configs/train_F.yaml"))
    cfg["scenario_library"] = None
    cfg["history_len"] = H
    cfg["env"]["max_steps"] = 30
    return build_env(cfg, seed=0)


def test_history_obs_shape_and_reset():
    env = _env()
    obs, _ = env.reset(seed=1)
    assert obs.shape == (BASE_DIM + PRIV_DIM + H * ROW_DIM,)
    assert np.all(obs[BASE_DIM + PRIV_DIM:] == 0.0)  # sin historial al empezar
    obs, *_ = env.step(np.array([0.5, -0.2], np.float32))
    last = obs[BASE_DIM + PRIV_DIM:].reshape(H, ROW_DIM)[-1]
    np.testing.assert_allclose(last[BASE_DIM:], [0.5, -0.2], atol=1e-6)


def test_dataset_windows_match_wrapper():
    """Dataset.windows reconstruye exactamente el historial que da HistoryObs."""
    env = _env()
    data = Dataset(H, 4, 100_000)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=0)
    rows, hists, all_hists = [], [], []
    episodes = 0
    while episodes < 3:  # cruza varios finales de episodio
        a = rng.uniform(-1, 1, 2).astype(np.float32)
        hists.append(obs[BASE_DIM + PRIV_DIM:].reshape(H, ROW_DIM))
        rows.append(np.concatenate([obs[:BASE_DIM], a]))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            data.add_episode(np.array(rows, np.float32), np.zeros((len(rows), PRIV_DIM), np.float32))
            all_hists += hists
            rows, hists = [], []
            episodes += 1
            obs, _ = env.reset()
    data.flush()
    np.testing.assert_allclose(data.windows(np.arange(len(data.rows))), np.array(all_hists), atol=1e-6)


def test_student_policy_geometry_from_map():
    env = _env()
    obs, _ = env.reset(seed=2)

    class Teacher:  # profesor falso: devuelve la mu que recibe
        def predict(self, x, deterministic=True):
            return x[:, BASE_DIM:BASE_DIM + 2], None

    pol = StudentPolicy(Student(H), Teacher(), H, geometry_from_map=True)
    mu_hat = pol.estimate(obs)[0]
    np.testing.assert_allclose(mu_hat[:3], obs[BASE_DIM:BASE_DIM + 3], atol=1e-6)
    with torch.no_grad():
        assert np.all((mu_hat >= 0) & (mu_hat <= 1))
    assert pol.act(obs).shape == (2,)


import pytest  # noqa: E402


@pytest.mark.parametrize("shared", [True, False])
def test_latent_student_matches_teacher_with_true_z(shared):
    """Modo latente: con z estimado = z real, el alumno actua igual que el oraculo E_lat
    (extractor compartido con el critico o separado, como en E_lat_sep)."""
    import torch
    from stable_baselines3 import PPO

    from headland_rl.adaptation import BASE_DIM, LatentExtractor, Student, StudentPolicy
    from headland_rl.envs.unmodeled import UnmodeledDynamics

    cfg = load_config("configs/train_E_lat.yaml")
    env = build_env(cfg, seed=0)
    assert env.observation_space.shape == (BASE_DIM + 14,)
    teacher = PPO("MlpPolicy", env, seed=0, device="cpu", policy_kwargs={
        "features_extractor_class": LatentExtractor,
        "features_extractor_kwargs": {"priv_dim": 14, "z_dim": 8}, "share_features_extractor": shared})
    assert (teacher.policy.features_extractor is teacher.policy.pi_features_extractor)
    obs, _ = env.reset(seed=1, options={"unmodeled": UnmodeledDynamics(slip_long=0.15, delay_steps=2)})
    assert obs[BASE_DIM + 7:].max() > 0  # la dinamica no modelada aparece en el vector privilegiado
    pol = StudentPolicy(Student(4, 8, 2, 8, "tanh", 3), teacher, 4, True, "latent", 14)
    priv = obs[None, BASE_DIM:]
    a_student = pol.act_with(obs[None, :BASE_DIM], pol.target(priv).numpy())
    a_teacher = teacher.predict(obs[None], deterministic=True)[0]
    assert np.allclose(a_student, a_teacher, atol=1e-6)
    assert pol.extractor.z_override is None
