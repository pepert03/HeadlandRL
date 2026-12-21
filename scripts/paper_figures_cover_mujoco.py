"""Figure 1 in MuJoCo (17 Dec 2026): an eval_set_v12 scenario on field terrain (mj1) in which, in the final
exam, the planner collides and the world model completes the turn. It is rerun here with the three systems to get
the paths; for the planner, the options it simulates at its first decision are also saved.

  python scripts/paper_figures_cover_mujoco.py criba 56 103 ...   -> runs/paper_figures/cover_mj_screening.csv
  python scripts/paper_figures_cover_mujoco.py case ID            -> runs/paper_figures/portada_mj_<ID>.pkl
  python scripts/paper_figures_cover_mujoco.py wm ID [k]          adds to that .pkl what the three models imagine at decision k

The 10 E_pert_obl policies are not available locally (only on CESGA): the planner runs without them, and the
screening (criba) shows whether it still reproduces the exam result.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "experiments/10_rollout"), str(ROOT / "experiments/21_latent")]
import numpy as np

import evaluate_regimes as ER

R = "all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E"
STUDENT = "runs/F_pert/seed_0/student_best.pt"
ROUND8_PLANNER = (f"rollout:{STUDENT}:pool={R}:model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:manoeuvres=reverse23"
          ":lazy=0.05:segments=5:w_switch=0.03:begin=1:residual=1")
LATENT_MODELS = "+".join(f"runs/latent31/seed_{s}/model.pt" for s in range(3))
SS10_R = f"latent:{LATENT_MODELS}:plan=0:im=10:pick=min:veto=-12:abort=-42:collision=2:crash_k=2:trace=1"
SYSTEMS = {"fpert": (STUDENT, "configs/train_F_pert.yaml", "map"), "round8": (ROUND8_PLANNER, "configs/train_F_pert.yaml", None),
            "ss10_r": (SS10_R, "configs/train_lat_mj.yaml", None)}
V12 = ROOT / "data/eval/eval_set_v12.json"
OUT_DIR = ROOT / "runs/paper_figures"


def args_for(system: str) -> argparse.Namespace:
    m, cfg, geo = SYSTEMS[system]
    return argparse.Namespace(model=m, config=str(ROOT / cfg), eval_set=str(V12), stochastic=False, outdir=str(OUT_DIR / "tmp"),
                              geometry=geo, mu_mode="true", unmodeled_level=0.5, gps_level=0.0, sensor_level=0.0,
                              physics="mujoco", terrain_level=1.0, terrain_family="field", held_out_level=0.0, alley_m=3.0,
                              max_steps=0, no_clip_privileged=False, workers=1)


def run_episode(system: str, scenario: dict, planner_options: bool = False) -> dict:
    """Actual path (states), outcome and, for the planner, the options simulated at the first decision."""
    a = args_for(system)
    env = ER._build(a)
    pol = ER.make_policy(a, env)[0]
    captured = {}
    if planner_options:
        import simulator

        orig_sim = type(pol)._simulate

        def _simulate(self, mu, candidates, *r, **k):
            if "X" in captured or len(candidates) < 3:  # the first decision with all candidates, with the most likely vehicle
                return orig_sim(self, mu, candidates, *r, **k)
            steps, orig_step_fn = [], simulator.BatchSim.step_idx

            def step_idx(sim, act):
                orig_step_fn(sim, act)
                steps.append(np.stack([sim.x + 0, sim.y + 0, sim.th + 0, sim.status + 0], -1))

            simulator.BatchSim.step_idx = step_idx
            try:
                out = orig_sim(self, mu, candidates, *r, **k)
            finally:
                simulator.BatchSim.step_idx = orig_step_fn
            captured["X"], captured["cands"], captured["score"] = np.stack(steps, 1), list(candidates), out[0]
            return out

        type(pol)._simulate = _simulate
    if system == "ss10_r":  # each ensemble decision: what it sees, its memory and the gear (to imagine later)
        captured["dec"], orig_c = [], pol._ensemble

        def _ensemble(obs, t0):
            captured["dec"].append((env.unwrapped._steps, np.array(obs, np.float32), pol._hist.copy(), int(env.unwrapped._gear)))
            return orig_c(obs, t0)

        pol._ensemble = _ensemble
    base = env.unwrapped
    captured["after"], orig_lane = [], base.continue_into_lane

    def continue_into_lane(d):  # records the stretch into the alley after arriving
        measure = base._measure
        base._measure = lambda: (measure(), captured["after"].append(base._state.copy()))[0]
        try:
            return orig_lane(d)
        finally:
            del base._measure

    base.continue_into_lane = continue_into_lane
    states = []
    orig_step = env.step

    def step(act):
        r = orig_step(act)
        states.append(base._state.copy())
        return r

    env.step = step
    row = ER.run_episode(env, pol, scenario, a.alley_m)
    S0 = np.array(scenario["start"], float)
    captured["after"] = np.array(captured["after"]).reshape(-1, 5)
    return {"row": row, "S": np.vstack([np.r_[S0[:3], 0, 0][None], np.array(states)]), **captured}


def main() -> None:
    mode, ids = sys.argv[1], [int(x) for x in sys.argv[2:]]
    scenarios = {s["id"]: s for s in json.load(open(V12, encoding="utf-8"))["scenarios"]}
    if mode == "criba":
        import csv

        out = OUT_DIR / "cover_mj_screening.csv"
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for i in ids:
                r = run_episode("round8", scenarios[i])["row"]
                w.writerow([i, r["success"], r["collided"], r["reason"], r["segments"], round(r["time_s"], 1)])
                f.flush()
                print(i, "ok" if r["success"] else "collides" if r["collided"] else "does not arrive", r["reason"], r["segments"], flush=True)
    elif mode == "wm":  # (c): the three proposals imagined by the three models at decision k (default: the 3rd)
        import torch

        import paper_figures as FP

        i, k = ids[0], (ids[1] if len(ids) > 1 else 2)
        case = pickle.load(open(OUT_DIR / f"portada_mj_{i}.pkl", "rb"))
        trs = []
        from tdmpc import Agent

        ags = [Agent.load(str(ROOT / r)) for r in LATENT_MODELS.split("+")]
        for sd in torch.load(FP.DATA_DIR / "translator.pt")["networks"]:
            r = FP.translator_net(); r.load_state_dict(sd); r.eval(); trs.append(r)
        step_idx, o, h, g = case["ss10_r"]["dec"][k]
        X, V, j = FP.imagine_proposals(ags, trs, torch.as_tensor(o), torch.as_tensor(h))
        S, v = case["ss10_r"]["S"], case["scen"]["params"]["vehicle"]
        n_p, n_m = X.shape[:2]
        with torch.enable_grad():
            Q, e = FP.fit_vehicle_path(X.reshape(n_p * n_m, *X.shape[2:]), S[step_idx], v["L"], np.radians(v["delta_max_deg"]), g < 0)
        Q = Q.reshape(n_p, n_m, *Q.shape[1:])
        P = Q[..., :2]
        print(f"t={step_idx * .1:.1f} s: chosen {j}, scores {np.round(V, 1)}; path fit {np.median(e):.2f} m; deviation between models at 5 s "
              f"{np.sqrt(((P - P.mean(1, keepdims=True)) ** 2).sum(-1).mean((0, 1)))[-1]:.2f} m")
        case["ss10_r"]["M"] = {"step": step_idx, "Q": Q, "V": V, "j": j, "reverse": g < 0}
        pickle.dump(case, open(OUT_DIR / f"portada_mj_{i}.pkl", "wb"))
    elif mode in ("round8", "ss10_r", "fpert"):  # reruns only that system
        i = ids[0]
        case = pickle.load(open(OUT_DIR / f"portada_mj_{i}.pkl", "rb"))
        case[mode] = run_episode(mode, scenarios[i], planner_options=mode == "round8")
        pickle.dump(case, open(OUT_DIR / f"portada_mj_{i}.pkl", "wb"))
        r = case[mode]["row"]
        print(i, mode, "ok" if r["success"] else "collides" if r["collided"] else "does not arrive", r["reason"], r.get("success_row"), len(case[mode]["after"]))
    else:
        i = ids[0]
        case = {"scen": scenarios[i], **{s: run_episode(s, scenarios[i], planner_options=s == "round8") for s in SYSTEMS}}
        pickle.dump(case, open(OUT_DIR / f"portada_mj_{i}.pkl", "wb"))
        for s in SYSTEMS:
            r = case[s]["row"]
            print(i, s, "ok" if r["success"] else "collides" if r["collided"] else "does not arrive", r["reason"], r["segments"], flush=True)


if __name__ == "__main__":
    main()
