"""Experimento 14 (cimientos): entradas escaladas dentro de la red y LayerNorm."""
import numpy as np
import pytest
import torch
from gymnasium import spaces

pytest.importorskip("stable_baselines3")

from headland_rl.config import build_env, load_config  # noqa: E402
from headland_rl.redes import ActorCriticLN, MlpLN, ObsScaler  # noqa: E402


def test_obs_scaler_lleva_los_limites_a_mas_menos_uno():
    sp = spaces.Box(low=np.array([-10.0, 0.0, -0.5], np.float32), high=np.array([20.0, 1.0, 0.83], np.float32))
    s = ObsScaler(sp)
    out = s(torch.as_tensor(np.stack([sp.low, sp.high, (sp.low + sp.high) / 2])))
    assert torch.allclose(out[0], -torch.ones(3)) and torch.allclose(out[1], torch.ones(3))
    assert torch.allclose(out[2], torch.zeros(3), atol=1e-6)
    assert not list(s.parameters())  # nada que aprender


def test_obs_scaler_rechaza_limites_infinitos():
    with pytest.raises(ValueError):
        ObsScaler(spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32))


def test_mlp_ln_tiene_ramas_separadas_y_layernorm():
    m = MlpLN(19, [64, 64], torch.nn.Tanh)
    assert m.latent_dim_pi == m.latent_dim_vf == 64
    assert sum(isinstance(x, torch.nn.LayerNorm) for x in m.policy_net) == 2
    pi, vf = m(torch.zeros(5, 19))
    assert pi.shape == vf.shape == (5, 64)
    assert m.policy_net[0].weight is not m.value_net[0].weight


@pytest.mark.parametrize("cond", ["E_pert_norm", "E_pert_norm_ln", "E_pert_lote_ancha"])
def test_politica_de_las_variantes_se_guarda_y_se_carga(tmp_path, cond):
    from stable_baselines3 import PPO

    cfg = load_config(f"configs/train_{cond}.yaml")
    pc = dict(cfg["ppo"])
    assert cfg["norm_reward"] and pc.pop("norm_obs")
    ln = bool(pc.pop("layer_norm", False))
    env = build_env(cfg, 0)
    kw = {"net_arch": pc.pop("net_arch"), "log_std_init": pc.pop("log_std_init"), "features_extractor_class": ObsScaler}
    model = PPO(ActorCriticLN if ln else "MlpPolicy", env, policy_kwargs=kw, seed=0, device="cpu", **pc)
    assert isinstance(model.policy.features_extractor, ObsScaler)
    assert isinstance(model.policy.mlp_extractor, MlpLN) == ln
    obs, _ = env.reset(seed=3)
    a0, _ = model.predict(obs, deterministic=True)
    # la primera capa oculta recibe entradas en [-1, 1], no metros
    f = model.policy.extract_features(torch.as_tensor(obs[None]))
    assert float(f.abs().max()) <= 1.0 + 1e-5
    model.save(str(tmp_path / "m"))
    a1, _ = PPO.load(str(tmp_path / "m"), device="cpu").predict(obs, deterministic=True)
    assert np.allclose(a0, a1)


# ---------------------------------------------------------------- parte C1: errores de localizacion que duran
def _env_gps(**kw):
    cfg = load_config("configs/train_E_pert_val.yaml")
    return build_env(cfg, 0, **kw)


def test_gps_apagado_no_cambia_nada():
    a, b = _env_gps(), _env_gps(gps_level=0.0)
    oa, _ = a.reset(seed=5, options={"scenario": 7})
    ob, _ = b.reset(seed=5, options={"scenario": 7})
    assert np.array_equal(oa, ob)
    for _ in range(30):
        oa, ra, *_ = a.step(np.array([0.8, 0.3], np.float32))
        ob, rb, *_ = b.step(np.array([0.8, 0.3], np.float32))
        assert np.array_equal(oa, ob) and ra == rb
    assert a.unwrapped._meas is a.unwrapped._state  # sin ruido ni gps, lo medido es el propio estado


def test_gps_no_cambia_el_movimiento_real_y_retrasa_la_pose():
    from headland_rl.envs.reservada import GpsError

    a = _env_gps()
    b = _env_gps(gps=GpsError(delay_steps=3))
    a.reset(seed=5, options={"scenario": 7})
    b.reset(seed=5, options={"scenario": 7})
    hist = [a.unwrapped._state.copy()]
    for _ in range(20):
        act = np.array([0.8, -0.4], np.float32)
        a.step(act)
        b.step(act)
        hist.append(a.unwrapped._state.copy())
        assert np.allclose(a.unwrapped._state, b.unwrapped._state)  # el vehiculo real hace lo mismo
    med = b.unwrapped.estado_medido()
    assert np.allclose(med[:3], hist[-4][:3])  # la pose es la de hace 3 pasos
    assert np.allclose(med[3:], hist[-1][3:])  # la velocidad y el volante, los de ahora


def test_gps_sesgo_tiene_la_desviacion_pedida_y_dura():
    from headland_rl.envs.reservada import NOMINAL_GPS, GpsError

    e = _env_gps(gps=GpsError(bias_std=0.05, bias_tau=20.0)).unwrapped
    e.reset(seed=1, options={"scenario": 7})
    err = []
    for _ in range(4000):
        e._medir()
        err.append(e._meas[:2] - e._state[:2])
    err = np.array(err)
    assert 0.03 < err.std() < 0.07
    paso = np.abs(np.diff(err, axis=0)).mean()
    assert paso < 0.01  # cambia poco de un paso al siguiente: no es ruido blanco
    assert NOMINAL_GPS.scaled(2).bias_std == 2 * NOMINAL_GPS.bias_std and NOMINAL_GPS.scaled(2).bias_tau == 20.0
