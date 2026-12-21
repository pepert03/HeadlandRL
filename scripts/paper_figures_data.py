"""Data for the new-style paper figures (samples of 16 Dec 2026). Uses dev_set_v2 only.

  python scripts/paper_figures_data.py probe        TurnWM decisions to train the latent -> pose translator
  python scripts/paper_figures_data.py repeated_runs    the same vineyard with many vehicles and terrains, per system
  -> runs/paper_figures/{probe,repetidas_<system>}.npz
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np

OUT_DIR = ROOT / "runs/paper_figures"
LATENT_MODELS = "+".join(f"runs/latent31/seed_{s}/model.pt" for s in range(3))
SYSTEMS = {  # model and configuration, as in exam.sh
    "turnwm": (f"latent:{LATENT_MODELS}:plan=0:im=10:pick=min:veto=-12:abort=-42:collision=2:crash_k=2:trace=1",
               "configs/train_lat_mj.yaml", None),
    "no_rule": (f"latent:{LATENT_MODELS}:plan=0:im=10:pick=min", "configs/train_lat_mj.yaml", None),
    "fpert": ("runs/F_pert/seed_0/student_best.pt", "configs/train_F_pert.yaml", "map"),
    "classical": ("classical:nominal", "configs/train_F_pert.yaml", None),
}


def prepare(system: str, sensor: float = 0.0):
    import evaluate_regimes as er
    import torch

    torch.set_num_threads(1)
    model_spec, cfg, geo = SYSTEMS[system]
    a = argparse.Namespace(model=model_spec, config=cfg, geometry=geo, outdir="x", mu_mode="true", stochastic=False,
                           no_clip_privileged=False, max_steps=0, unmodeled_level=0.5, sensor_level=sensor,
                           held_out_level=0.0, gps_level=0.0, physics="mujoco", terrain_level=1.0,
                           terrain_family="field")
    env = er._build(a)
    return env, er.make_policy(a, env)[0]


def load_scenarios() -> list[dict]:
    return json.load(open(ROOT / "data/eval/dev_set_v2.json", encoding="utf-8"))["scenarios"]


def episode_params(s: dict):
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    return EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]), crop=CropParams(**s["params"]["crop"]))


_W: dict = {}


def _ini(system: str, sensor: float, inside: bool = False) -> None:
    _W["dentro"] = inside
    _W["env"], _W["pol"] = prepare(system, sensor)


def _probe(s: dict) -> dict:
    """Drives a scenario and records, at each decision, what the encoder sees and the true pose. In odd-numbered
    scenarios the command is noisy, so that the translator also sees places TurnWM would not go to."""
    env, pol = _W["env"], _W["pol"]
    b = env.unwrapped
    start = list(s["start"])
    if _W.get("dentro"):  # starts from inside the alley, so that the translator also learns those positions
        start[1] -= float(np.random.default_rng([s["id"], 7]).uniform(0, 2.3))
    obs, _ = env.reset(seed=s["id"], options={"params": episode_params(s), "start": start, "mirror": False})
    rng, noise, sigma = np.random.default_rng(s["id"]), np.zeros(2), 0.6 * (s["id"] % 2)
    O, H, S, A, ended = [], [], [], [], False
    while not ended:
        new_item = b._steps % pol.agent.cfg.action_repeat == 0
        a = np.asarray(pol(obs), dtype=np.float32)
        if new_item:
            noise = 0.8 * noise + 0.6 * sigma * rng.normal(size=2)
            O.append(np.array(obs)); H.append(pol._hist.copy()); S.append(b._state.copy())
        a = np.clip(a + noise, -1, 1).astype(np.float32)
        pol._a = a  # the memory must hold the command actually given
        if new_item:
            A.append(a)
        obs, _, te, tr, info = env.step(a)
        ended = te or tr
    return {"id": s["id"], "O": np.array(O, np.float32), "H": np.array(H, np.float32), "S": np.array(S),
            "A": np.array(A), "end_state": b._state.copy(), "ok": int(info["success"] and not info["collided"])}


def probe(workers: int, inside: bool = False) -> None:
    with mp.get_context("spawn").Pool(workers, _ini, ("no_rule", 0.0, inside)) as p:
        R = []
        for k, r in enumerate(p.imap_unordered(_probe, load_scenarios()), 1):
            R.append(r)
            if k % 100 == 0:
                print(k, flush=True)
    np.savez_compressed(OUT_DIR / ("probe_inside.npz" if inside else "probe.npz"), O=np.concatenate([r["O"] for r in R]),
                        H=np.concatenate([r["H"] for r in R]), S=np.concatenate([r["S"] for r in R]),
                        A=np.concatenate([r["A"] for r in R]),
                        ep=np.concatenate([np.full(len(r["O"]), r["id"]) for r in R]))
    print("decisions", sum(len(r["O"]) for r in R), "successes", np.mean([r["ok"] for r in R]))


def follow_alley(b, until_y: float, max_time: float = 60.0) -> list[np.ndarray]:
    """Simple row follower (pure pursuit on the alley centreline, 0.5 m/s) up to y = until_y, with the same
    dynamics as the episode. Like HeadlandEnv.continue_into_lane, but for the exit alley."""
    v, S = b.params.vehicle, [b._state.copy()]
    while b._state[1] < until_y and len(S) * b.dt < max_time:
        x, _, th = b._state[:3]
        dx, dy = -x, 2.0  # look-ahead point: 2 m ahead on the centreline
        lat = -np.sin(th) * dx + np.cos(th) * dy
        b._move(0.5, float(np.clip(np.arctan(v.L * 2.0 * lat / (dx * dx + dy * dy)), -v.delta_max, v.delta_max)))
        S.append(b._state.copy())
    return S


def _repeated(arg) -> dict:
    """Alley to alley: a row follower drives the vehicle to the headland, the system performs the turn and the
    follower drives it into the next alley. The vineyard is that of scenario `s`; the vehicle, the terrain and the
    exact spot where the turn starts come from seed k (the same for all systems)."""
    s, k = arg
    from headland_rl.envs.randomization import sample_vehicle

    env, pol = _W["env"], _W["pol"]
    b = env.unwrapped
    p, rng = episode_params(s), np.random.default_rng([s["id"], k])
    p = replace(p, vehicle=sample_vehicle(rng, b.ranges, p.vehicle, True))
    start = [rng.normal(0, 0.10), -2.5, np.pi / 2 + np.radians(rng.normal(0, 3.0))]
    env.reset(seed=10_000 + k, options={"params": p, "start": start, "mirror": False})
    before = np.array(follow_alley(b, rng.normal(0, 0.10)))
    obs, _ = env.reset(seed=10_000 + k, options={"params": p, "start": before[-1][:3].tolist(), "mirror": False})
    S, ended = [b._state.copy()], False
    while not ended:
        obs, _, te, tr, info = env.step(pol(obs))
        ended = te or tr
        S.append(b._state.copy())
    ok, after, continues = int(info["success"] and not info["collided"]), [], None
    if ok:
        measure = b._measure
        b._measure = lambda: (measure(), after.append(b._state.copy()))[0]
        continues = b.continue_into_lane(2.5)
        del b._measure
    v = p.vehicle
    return {"k": k, "before": before, "S": np.array(S), "after": np.array(after).reshape(-1, 5), "ok": ok,
            "continues": continues, "collision": int(info["collided"]), "t": info["steps"] * b.dt,
            "veh": np.array([v.L, v.delta_max_deg, v.width, v.front_overhang, v.rear_overhang])}


def repeated_runs(system: str, ids: list[int], n: int, workers: int) -> None:
    E = {s["id"]: s for s in load_scenarios()}
    with mp.get_context("spawn").Pool(workers, _ini, (system, 1.0)) as p:
        for i in ids:
            R = list(p.imap(_repeated, [(E[i], k) for k in range(n)]))
            np.savez_compressed(OUT_DIR / f"calles_{system}_{i}.npz", R=np.array(R, dtype=object),
                                crop=json.dumps(E[i]["params"]["crop"]))
            print(system, i, "success", sum(r["ok"] for r in R), "collision", sum(r["collision"] for r in R), "enters the alley", sum(bool(r["continues"] and r["continues"]["ok"]) for r in R), "of", n,
                  flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["probe", "probe_inside", "repeated_runs"])
    ap.add_argument("--system", default="turnwm", choices=list(SYSTEMS))
    ap.add_argument("--ids", type=int, nargs="+", default=[])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    probe(a.workers, a.what == "probe_inside") if a.what.startswith("probe") else repeated_runs(a.system, a.ids, a.n, a.workers)
