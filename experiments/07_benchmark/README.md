# 07 · Public HeadlandTurn benchmark

**Idea.** Publish the environment, the exam protocol and all the baselines as a benchmark, so that others can compare adaptation methods on agricultural manoeuvres with reversing.

## What it includes

- **Environment** `HeadlandTurn-v0`: bicycle model with first-order delays, gear change with latency, full footprint and optional unmodelled dynamics.
- **Protocol:** 300 fixed scenarios in five situations (in-distribution, OOD in geometry, in dynamics and joint, feasibility boundary) plus the nominal diagnostic. Wilson intervals. Recognising an infeasible case = not colliding in it.
- **Extra track:** "unmodelled dynamics" (experiment 01), levels 0.5 and 1.
- **Baselines:**
  - A–F, D with memory and F-JEPA;
  - **classical:** Hybrid A* (with the true parameters, or with the Twizy's nominal ones) + pure pursuit with gear logic ([classical.py](classical.py)).

## Usage

```bash
# evaluate all the entries of benchmark.yaml and write the leaderboard
uv run python experiments/07_benchmark/run_benchmark.py --entries experiments/07_benchmark/benchmark.yaml
# classical baseline only
uv run python experiments/07_benchmark/run_benchmark.py --only classical_true classical_nominal
# data package for publication (exam scenarios, libraries, configurations)
uv run python experiments/07_benchmark/export_package.py --out dist/headlandturn_benchmark.zip
```

**Output:** `experiments/07_benchmark/results/clasificacion.md`, with success on the feasible scenarios per situation, collisions, time, segments, smoothness and recognition of infeasible cases.

## How to add a method

An entry in `benchmark.yaml` with `type: sb3` (.zip model), `type: student` (step F student .pt) or `type: python` (`module:function` that receives the environment and returns the policy).
