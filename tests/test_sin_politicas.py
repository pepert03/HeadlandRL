"""Experimento 14, parte B: el seguidor clasico como funcion pura y el planificador sin politicas aprendidas."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("experiments/07_benchmark", "experiments/10_rollout", "experiments/14_cimientos"):
    sys.path.insert(0, str(ROOT / d))

from headland_rl.config import build_env, load_config  # noqa: E402


@pytest.fixture(scope="module")
def env():
    cfg = load_config(str(ROOT / "configs/train_F_pert.yaml"))
    cfg = {k: v for k, v in cfg.items() if k not in ("history_len", "adaptation")}
    cfg["unmodeled_level"] = 0.0
    return build_env(cfg, 0)


def test_orden_seguidor_es_lo_que_ordena_la_clasica(env):
    """PathTrackerPolicy y la funcion pura dan la misma orden en todos los pasos de un episodio."""
    import clasico

    pol = clasico.make_policy(env, vehicle="real")
    obs, _ = env.reset(seed=11, options={"scenario": 5})
    base = env.unwrapped
    for _ in range(400):
        segs, k, idx = pol.segs, pol.k, pol.idx
        est = base.estado_medido()
        a = pol(obs)
        if segs is pol.segs and segs and k < len(segs) and pol.n_replans == 0:
            v, d, k2, i2, ev = clasico.orden_seguidor(est, segs, k, idx, pol._model(), **clasico.PAR_SEGUIDOR)
            assert (k2, i2) == (pol.k, pol.idx)
            if ev != "desvio":
                assert np.allclose(pol._normalize(v, d), a)
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break


def test_planificador_sin_politicas_completa_un_escenario_sencillo(env):
    import sin_politicas

    pol = sin_politicas.make_policy(env, "hipotesis=2:particulas=128")
    obs, _ = env.reset(seed=3, options={"scenario": 5})
    info = {}
    for _ in range(env.unwrapped.max_steps):
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            break
    assert pol.extra["candidatas"] >= 1 and pol.extra["planes"] >= 1
    assert not info["collided"]
    assert info["success"]
