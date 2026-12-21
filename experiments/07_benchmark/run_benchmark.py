"""Evaluates the entries of benchmark.yaml with the exam protocol and writes the leaderboard.

Reuses run_episode / summarize from scripts/evaluate_regimes.py, so the
metrics are exactly those of the exam. With `--unmodeled L` unmodelled dynamics
of level L are added (extra track, experiment 01).

  uv run python experiments/07_benchmark/run_benchmark.py --entries experiments/07_benchmark/benchmark.yaml
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from common import EVAL_SET, ROOT, build_env, load_config  # noqa: E402
from evaluate_regimes import run_episode, summarize  # noqa: E402
from headland_rl.envs.unmodeled import sample_unmodeled  # noqa: E402

REGIMES = ["id", "ood_geometry", "ood_dynamics", "ood_joint", "feasibility_edge", "nominal"]


def make_policy(entry: dict, env, seed: int | None):
    model = entry["model"].format(seed=seed) if seed is not None else entry["model"]
    if entry["type"] == "sb3":
        from stable_baselines3 import PPO

        m = PPO.load(str(ROOT / model), device="cpu")
        return lambda obs: m.predict(obs, deterministic=True)[0]
    if entry["type"] == "student":
        from headland_rl.adaptation import load_student

        return load_student(str(ROOT / model), entry.get("geometry", "map") == "map")
    mod, fn = model.split(":")
    return getattr(importlib.import_module(mod), fn)(env, **entry.get("kwargs", {}))


def evaluate(entry: dict, scenario: list[dict], level: float, seed: int | None) -> dict:
    env = build_env(load_config(str(ROOT / entry["config"])))
    policy = make_policy(entry, env, seed)
    if level > 0:
        # same perturbation for all methods in each scenario
        orig_reset = env.reset

        def reset(**kw):
            sid = kw.get("seed", 0) or 0
            opts = dict(kw.get("options") or {})
            opts["unmodeled"] = sample_unmodeled(np.random.default_rng(10_007 + sid), level)
            return orig_reset(seed=kw.get("seed"), options=opts)

        env.reset = reset
    rows = [run_episode(env, policy, s) for s in scenario]
    return summarize(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", default=str(HERE / "benchmark.yaml"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--unmodeled", type=float, default=0.0)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    entries = yaml.safe_load(Path(args.entries).read_text(encoding="utf-8"))["entries"]
    if args.only:
        entries = [e for e in entries if e["name"] in args.only]
    scenario = json.loads(EVAL_SET.read_text(encoding="utf-8"))["scenarios"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = {}
    for e in entries:
        seeds = e.get("seeds", [None])
        per_seed = []
        for s in seeds:
            try:
                per_seed.append(evaluate(e, scenario, args.unmodeled, s))
            except FileNotFoundError as err:
                print(f"  {e['name']} seed {s}: missing {err.filename}, skipped")
        if per_seed:
            table[e["name"]] = per_seed
            (out / f"{e['name'].replace(' ', '_')}_nivel{args.unmodeled:g}.json").write_text(
                json.dumps(per_seed, indent=1))
            print(f"{e['name']}: {len(per_seed)} seeds", flush=True)

    def cell(runs, reg, key, pct=True):
        v = [r[reg].get(key) for r in runs if reg in r and r[reg].get(key) is not None]
        if not v:
            return "-"
        m, s = float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        return f"{100 * m:.0f} ± {100 * s:.0f}" if pct else f"{m:.2f}"

    lines = [f"# HeadlandTurn leaderboard (unmodelled dynamics: level {args.unmodeled:g})", "",
             "Success on feasible scenarios (%, mean ± standard deviation across seeds)", "",
             "| Method | " + " | ".join(REGIMES) + " | Recognises infeasible | Collisions (id) | Segments (id) | Roughness δ (id) [°] |",
             "|---|" + "---|" * (len(REGIMES) + 4)]
    for name, runs in table.items():
        lines.append(f"| {name} | " + " | ".join(cell(runs, r, "success_rate_feasible") for r in REGIMES)
                     + f" | {cell(runs, 'feasibility_edge', 'recognition_rate')} | {cell(runs, 'id', 'collision_rate')}"
                     + f" | {cell(runs, 'id', 'segments_success', False)} | {cell(runs, 'id', 'smooth_delta_deg', False)} |")
    md = "\n".join(lines) + "\n"
    (out / f"clasificacion_nivel{args.unmodeled:g}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
