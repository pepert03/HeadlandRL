"""Experiment 21: latent world model (experiments/21_latent)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/21_latent"))

from train_latent import ReplayBuffer  # noqa: E402
from tdmpc import Agent, Cfg  # noqa: E402


def test_two_hot_round_trip():
    ag = Agent(Cfg())
    v = torch.tensor([-60.0, -0.1, 0.0, 3.0, 100.0])
    th = ag.two_hot(v)
    assert torch.allclose(th.sum(-1), torch.ones(5))
    assert torch.allclose(ag.from_logits(torch.log(th + 1e-12)), v, atol=1e-3, rtol=1e-3)


def test_replay_does_not_cross_episodes():
    mem = ReplayBuffer(100, 19)
    n = 30
    cut = np.zeros(n, np.float32)
    cut[[9, 19, 29]] = 1  # three 10-step episodes
    mem.add({"o": np.zeros((n, 19), np.float32), "o2": np.zeros((n, 19), np.float32),
               "a": np.zeros((n, 2), np.float32), "r": np.arange(n, dtype=np.float32), "done": cut, "cut": cut})
    o, a, r, o2, ended, val = mem.sample(500, 3, np.random.default_rng(0))
    assert o.shape == (3, 500, 19) and val.shape == (3, 500)
    r, val = r.numpy(), val.numpy()
    assert np.all(val[0] == 1)
    for b in range(500):
        for t in (1, 2):
            same = (r[t, b] // 10 == r[0, b] // 10) and r[t, b] == r[0, b] + t
            assert bool(val[t, b]) == bool(same)


def test_learns_toy_problem():
    """Reward = first coordinate of the command: after learning, the policy and the planner increase it."""
    torch.manual_seed(0)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64)
    ag = Agent(c)
    ag.prepare()
    rng = np.random.default_rng(0)
    first = None
    for _ in range(300):
        o = torch.from_numpy(rng.normal(size=(3, 64, 19)).astype(np.float32))
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        d = ag.update(o, a, a[..., 0].clone(), o, torch.zeros(3, 64), torch.ones(3, 64))
        first = first or d["rew"]
    assert d["rew"] < first
    obs = rng.normal(size=19).astype(np.float32)
    assert ag.policy(obs)[0] > 0.5
    a = ag.plan(obs, True, explore=False)
    assert a.shape == (2,) and np.all(np.abs(a) <= 1) and a[0] > 0.5


def test_terrain_drawn_from_range():
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from headland_rl.envs.headland_env import HeadlandTurnEnv

    env = HeadlandTurnEnv(physics="mujoco", terrain_range=(0.0, 2.0))
    mus = []
    for s in range(6):
        env.reset(seed=s)
        mus.append(env.terrain.mu)
    assert len(set(mus)) > 1 and min(mus) >= 0.3 and max(mus) <= 1.0


def test_second_version_starts_as_identity_and_learns():
    torch.manual_seed(0)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64, action_repeat=5, residual=True, w_end=5.0)
    ag = Agent(c)
    ag.prepare()
    z = ag.encode(torch.randn(7, 19))
    assert torch.allclose(ag.next_latent(z, torch.rand(7, 2)), z, atol=1e-4)  # 'changes nothing' at the start
    rng = np.random.default_rng(0)
    for _ in range(200):
        o = torch.from_numpy(rng.normal(size=(3, 64, 19)).astype(np.float32))
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        d = ag.update(o, a, a[..., 0].clone(), o, torch.zeros(3, 64), torch.ones(3, 64))
    assert np.isfinite(d["total"]) and ag.policy(rng.normal(size=19).astype(np.float32))[0] > 0.5


def test_action_repeat_sums_reward_and_stops_at_end():
    from train_latent import RepeatAction

    class False_:
        unwrapped = None

        def __init__(self):
            self.n = 0

        def step(self, a):
            self.n += 1
            return self.n, 1.0, self.n == 7, False, {}

    env = RepeatAction(False_(), 5)
    assert env.step(0)[:3] == (5, 5.0, False)
    assert env.step(0)[:3] == (7, 2.0, True)


def test_other_size_and_cpu_weights(tmp_path):
    # the learner may run on GPU and with larger layers; what it publishes is always loaded on CPU
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    ag = Agent(Cfg(latent=64, hidden=64, action_repeat=5, residual=True, w_end=5.0)).to(disp)
    ag.prepare()
    mem = ReplayBuffer(200, 19)
    rng = np.random.default_rng(0)
    mem.add({"o": rng.normal(size=(150, 19)), "a": rng.uniform(-1, 1, (150, 2)), "r": rng.normal(size=150),
               "o2": rng.normal(size=(150, 19)), "done": np.zeros(150), "cut": np.zeros(150)})
    sample_batch = mem.sample(32, 3, rng, disp)
    assert sample_batch[0].device.type == disp
    assert np.isfinite(ag.update(*sample_batch)["total"])
    p = ag.weights()
    assert all(v.device.type == "cpu" for v in p["model"].values())
    torch.save(p, tmp_path / "m.pt")
    other = Agent.load(str(tmp_path / "m.pt"))
    assert other.cfg.latent == 64
    assert other.plan(np.zeros(19, np.float32), True, explore=False).shape == (2,)


# ---------------------------------------------------------------- experiment 29: memory instead of the filter
def test_trace_in_vehicle_frame():
    from tdmpc import SUB, TRACE_DIM, trace

    # moves 0.1 m per step facing +y: in vehicle axes it is pure forward motion, no lateral offset
    e = [(0.0, 0.1 * i, np.pi / 2, 0.8, 0.3) for i in range(SUB + 1)]
    f = trace(e, np.array([0.5, -0.2]), -1)
    assert f.shape == (TRACE_DIM,)
    assert np.allclose(f[0:5], [1.0, 0.0, 0.0, 0.8, 0.5], atol=1e-6)
    assert np.allclose(f[5 * SUB:], [0.5, -0.2, -1.0, 1.0, 1.0])
    short = trace(e[:3], np.zeros(2), 1)  # the episode ended after 2 steps
    assert np.allclose(short[10:25], 0) and short[5 * SUB + 3] == pytest.approx(2 / SUB)


def test_replay_gives_same_window_as_driving():
    from tdmpc import TRACE_DIM

    K, n = 4, 30
    mem = ReplayBuffer(100, 19, K)
    cut = np.zeros(n, np.float32)
    cut[[9, 19, 29]] = 1  # three 10-decision episodes
    m = np.zeros((n, TRACE_DIM), np.float32)
    m[:, 0] = np.arange(n) + 1  # each row carries its own index
    mem.add({"o": np.zeros((n, 19), np.float32), "o2": np.zeros((n, 19), np.float32),
               "a": np.zeros((n, 2), np.float32), "r": np.arange(n, dtype=np.float32), "done": cut, "cut": cut,
               "m": m, "step": np.arange(n, dtype=np.float32) % 10})
    sample_batch = mem.sample(300, 3, np.random.default_rng(0))
    assert len(sample_batch) == 7
    r, val, h = sample_batch[2].numpy(), sample_batch[5].numpy(), sample_batch[6].numpy()
    assert h.shape == (300, K + 3, TRACE_DIM)
    for b in range(300):
        i = int(r[0, b])  # transition index
        start = 10 * (i // 10)
        before = [j + 1 for j in range(max(start, i - K), i)]
        assert list(h[b, :K, 0]) == [0.0] * (K - len(before)) + before  # what it had seen when deciding
        for s in range(3):  # then, the decisions of the sequence itself while the episode continues
            if val[s, b]:
                assert h[b, K + s, 0] == i + s + 1


def test_memory_model_masks_vehicle_and_uses_memory():
    from tdmpc import TRACE_DIM

    torch.manual_seed(0)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64, action_repeat=5, residual=True,
            w_end=5.0, mem=6, w_aux=1.0)
    ag = Agent(c)
    ag.prepare()
    o = torch.randn(5, 19)
    h = torch.randn(5, 6, TRACE_DIM)
    or_other = o.clone()
    or_other[:, 15:19] = torch.rand(5, 4)
    assert torch.allclose(ag.encode(o, h), ag.encode(or_other, h))  # the 4 parameters are masked
    assert not torch.allclose(ag.encode(o, h), ag.encode(o, torch.randn(5, 6, TRACE_DIM)))
    # the auxiliary head learns to read from memory a 'vehicle' that is only present there
    rng = np.random.default_rng(0)
    first = None
    for _ in range(300):
        ob = torch.from_numpy(rng.normal(size=(3, 64, 19)).astype(np.float32))
        veh = torch.from_numpy(rng.uniform(0, 1, size=(64, 4)).astype(np.float32))
        ob[0, :, 15:19] = veh
        hh = torch.zeros(64, 6 + 3, TRACE_DIM)
        hh[:, :, :4] = veh[:, None, :]
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        d = ag.update(ob, a, a[..., 0].clone(), ob, torch.zeros(3, 64), torch.ones(3, 64), hh)
        first = first or d["aux"]
    assert np.isfinite(d["total"]) and d["aux"] < 0.5 * first
    obs = rng.normal(size=19).astype(np.float32)
    hist = np.zeros((6, TRACE_DIM), np.float32)
    assert ag.plan(obs, True, explore=False, hist=hist).shape == (2,)
    assert ag.policy(obs, hist=hist).shape == (2,) and ag.estimated_vehicle(hist).shape == (4,)


def test_memory_model_drives_in_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from headland_rl.config import build_env, load_config
    from latent import make_policy
    from tdmpc import TRACE_DIM

    monkeypatch.chdir(root)
    torch.manual_seed(0)
    c = dict(hidden=32, latent=32, action_repeat=5, residual=True, w_end=5.0, mem=8, w_aux=1.0)
    for s in range(2):
        torch.save(Agent(Cfg(**c)).weights(), tmp_path / f"m{s}.pt")
    env = build_env(load_config("configs/train_lat_mj.yaml"))
    import os

    rel = os.path.relpath(tmp_path, root).replace("\\", "/")  # model:planner_options does not accept the ':' in C:/...
    for spec in (f"{rel}/m0.pt:plan=0", f"{rel}/m0.pt+{rel}/m1.pt:plan=0:im=2:pick=min"):
        pol = make_policy(env, spec)
        obs, _ = env.reset(seed=3)
        for _ in range(23):
            obs, _, term, trunc, _ = env.step(pol(obs))
            if term or trunc:
                break
        assert pol._hist.shape == (8, TRACE_DIM)
        assert pol._hist[-1, -1] == 1.0 and pol._hist[-4, -1] == 1.0 and pol._hist[0, -1] == 0.0  # 4 decisions seen
        assert "err_mem" in pol.extra


# ---------------------------------------------------------------- experiment 30: map instead of the 3 numbers
def test_replay_stores_maps_per_transition():
    n, L = 60, 8
    mem = ReplayBuffer(100, 19, 0, L)
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, size=(n + 1, L, L)).astype(np.uint8)  # the map before each decision and the final one
    cut = np.zeros(n)
    cut[[19, 39, 59]] = 1.0
    o = np.zeros((n, 19))
    o[:, 0] = np.arange(n)
    mem.add({"o": o, "a": np.zeros((n, 2)), "r": np.zeros(n), "o2": o, "done": cut, "cut": cut,
               "g": g[:-1], "g2": g[1:]})
    sample_batch = mem.sample(200, 3, np.random.default_rng(1))
    assert len(sample_batch) == 9 and sample_batch[6] is None  # no decision memory: a gap, then the two maps
    g0, g2 = sample_batch[7], sample_batch[8]
    assert g0.shape == (200, L, L) and g2.shape == (3, 200, L, L) and g0.dtype == torch.uint8
    i0 = sample_batch[0][0, :, 0].long().numpy()
    val = sample_batch[5].numpy()
    for b, i in enumerate(i0):
        assert (g0[b].numpy() == g[i]).all()
        for s in range(3):
            if val[s, b]:
                assert (g2[s, b].numpy() == g[i + s + 1]).all()


def test_map_model_masks_vineyard_numbers_and_uses_map():
    torch.manual_seed(0)
    # learning rate x10 and encoder at the same rate: with the defaults it learns just as well (correlation 0.999),
    # but needs about 4,000 updates instead of 800 (measured on 8 Dec 2026)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64, action_repeat=5, residual=True,
            w_end=5.0, local_map=32, lr=3e-3, enc_lr_scale=1.0)
    ag = Agent(c)
    ag.prepare()
    assert any(p is q for p in ag.vis.parameters() for q in ag.opt.param_groups[0]["params"])  # the vision module learns
    o = torch.randn(5, 19)
    g = torch.randint(0, 256, (5, 32, 32), dtype=torch.uint8)
    or_other = o.clone()
    or_other[:, 12:15] = torch.rand(5, 3)
    assert torch.allclose(ag.encode(o, local_map=g), ag.encode(or_other, local_map=g))  # the 3 numbers are masked
    assert not torch.allclose(ag.encode(o, local_map=g), ag.encode(o, local_map=255 - g))
    or_other[:, 15:19] += 1.0
    assert not torch.allclose(ag.encode(o, local_map=g), ag.encode(or_other, local_map=g))  # the vehicle is visible
    # learns a reward that can only be known by looking at the map: the height of the edge. Within each sequence
    # neither the observation nor the map changes: if they changed at random, latent consistency would teach the
    # encoder to ignore them (pure randomness cannot be predicted)
    rng = np.random.default_rng(0)

    def sample_batch():
        ob = torch.from_numpy(np.tile(rng.normal(size=(1, 64, 19)), (3, 1, 1)).astype(np.float32))
        level = rng.uniform(0, 1, size=(64, 1, 1))
        rows = np.arange(32)[None, :, None] / 32.0  # occupied above row `level`, like an edge
        gg = torch.from_numpy(np.broadcast_to((rows > level).astype(np.uint8) * 255, (64, 32, 32)).copy())
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        r = torch.from_numpy(np.tile(4.0 * level[:, 0, 0] - 2.0, (3, 1)).astype(np.float32))
        return ob, a, r, gg

    for _ in range(800):
        ob, a, r, gg = sample_batch()
        d = ag.update(ob, a, r, ob, torch.zeros(3, 64), torch.ones(3, 64), None, gg, gg.expand(3, -1, -1, -1))
    assert np.isfinite(d["total"])
    ob, a, r, gg = sample_batch()
    with torch.no_grad():
        prediction = ag.reward(ag.encode(ob[0], local_map=gg), a[0])
    corr = float(np.corrcoef(prediction.numpy(), r[0].numpy())[0, 1])
    assert corr > 0.9, corr  # without looking at the map it would be 0
    obs = rng.normal(size=19).astype(np.float32)
    local_map = np.zeros((32, 32), np.uint8)
    assert ag.plan(obs, True, explore=False, local_map=local_map).shape == (2,)
    assert ag.policy(obs, local_map=local_map).shape == (2,)
    # with both map and memory, each masks its own inputs
    from tdmpc import TRACE_DIM

    two_rows = Agent(Cfg(hidden=32, latent=32, local_map=32, mem=4))
    z = two_rows.encode(o, torch.randn(5, 4, TRACE_DIM), local_map=g)
    assert z.shape == (5, 32) and torch.isfinite(z).all()


def test_map_model_drives_in_evaluation(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.local_map import occupancy_map
    from latent import make_policy

    monkeypatch.chdir(root)
    torch.manual_seed(0)
    c = dict(hidden=32, latent=32, action_repeat=5, residual=True, w_end=5.0, local_map=32)
    for s in range(2):
        torch.save(Agent(Cfg(**c)).weights(), tmp_path / f"m{s}.pt")
    env = build_env(load_config("configs/train_lat_mj.yaml"))
    import os

    rel = os.path.relpath(tmp_path, root).replace("\\", "/")
    for spec in (f"{rel}/m0.pt:plan=0", f"{rel}/m0.pt", f"{rel}/m0.pt+{rel}/m1.pt:plan=0:im=2:pick=min"):
        pol = make_policy(env, spec)
        obs, _ = env.reset(seed=3)
        b = env.unwrapped
        for k in range(11):
            before = b._state[:3].copy()
            obs, _, term, trunc, _ = env.step(pol(obs))
            if k % 5 == 0:  # at each decision it sees the map of where it actually is
                assert (pol._g == occupancy_map(*before, b.params.crop)).all()
            if term or trunc:
                break
        assert pol._g.shape == (32, 32) and 0 < pol._g.mean() < 255
