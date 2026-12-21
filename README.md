# HeadlandRL

Code and data for the paper **"Reinforcement learning with system-identifying world models for robust headland turns of autonomous agricultural vehicles"** (Ridruejo-Tuñón, Altares-López and Bengochea-Guevara, 2026).

An autonomous vehicle in a vineyard has to turn at the end of every row, often in a headland only a few metres wide, where the turn needs several segments with reverse driving and every error can damage the crop. This repository contains the simulated vehicle and vineyard, the reinforcement-learning policies, the decision-time planner that uses them with an identified kinematic model, the latent world model (TD-MPC2 style, trained in MuJoCo) that identifies the vehicle from its own motion, the baselines (Hybrid A* with a tracker, MPPI and trajectory optimisation) and every script that produced the tables and figures of the paper.

The reference vehicle is the Renault Twizy automated by the Centre for Automation and Robotics (CSIC-UPM) for vineyard monitoring. Everything here runs in simulation.

<p align="center">
  <img src="docs/media/rollout_gallery.gif" alt="Decision-time planner on several vineyards and vehicles" width="760">
</p>

## Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev --group train --group physics
uv run pytest -q
```

The `physics` group installs MuJoCo, which the world model and its tests need. Torch is installed for CPU; remove the `pytorch-cpu` index in `pyproject.toml` to train the world model on a GPU.

## How the paper maps to the code

| Paper | Code |
|---|---|
| §2.1 Simulated vehicle and headland | `src/headland_rl/envs/` (`headland_env.py` environment, `geometry.py` footprint collisions, `params.py` ranges, `unmodeled.py` and `held_out.py` perturbations, `mujoco_physics.py` MuJoCo vehicle, `local_map.py` occupancy map), `configs/env_default.yaml` |
| §2.2 Reinforcement-learning policies (conditions A–F) | `scripts/train.py` (PPO), `scripts/train_F.py` and `src/headland_rl/adaptation.py` (student with history encoder), `configs/train_*.yaml` |
| §2.3 Decision-time planning with online identification | `experiments/10_rollout/` (`rollout.py` planner, `simulator.py` batched kinematic simulator, `identifier.py` particle filter), rounds in `13_oblique`, `14_foundations`, `15_pool`, `17_long_manoeuvres` |
| §2.4 Latent world model | `experiments/21_latent/` (`tdmpc.py` model, `train_latent.py` training, `latent.py` driving and ensembles, `stop_rule.py` stop rule), final configuration `configs/train_lat_mj_c6s_t20.yaml` |
| §3.1 Experimental setup and evaluation sets | `scripts/build_eval_set.py`, `scripts/derive_exam.py`, `scripts/evaluate_regimes.py`, `data/eval/` |
| §3.2 From single policies to planning | `experiments/10_rollout`–`17_long_manoeuvres`, `scripts/compare_levels.py` |
| §3.3 World model (ablation) | `experiments/21_latent`–`33_latent_stop`, each with its README |
| §3.4 Comparative benchmark | `experiments/36_final_exam` (first exam), `experiments/38_mppi` (Hybrid A* + MPPI), `experiments/39_revision` (ten ensembles, trajectory optimisation, fine-tuned PPO, final tables) |
| Appendix: generalisation without retraining | `experiments/11_robustness`, `experiments/20_other_physics` |
| Appendix: other approaches evaluated | `experiments/01_label_free_adaptation`, `02_safety_monitor`, `04_latent_world_model`, `07_benchmark`–`09_hybrid`, `16_hybrid_model`, `19_feasibility`, `22_latent_large`–`35_rule_new_physics` |
| Figures | `scripts/paper_figures*.py` (data first with `paper_figures_data.py`), `scripts/paper_videos.py` |

[experiments/README.md](experiments/README.md) lists every experiment with its question and what it depends on. Each experiment folder has a README with its rules, fixed before running it, and its result.

## Reproducing the final comparison

The final tables come from evaluating every controller once on `data/eval/eval_set_v13.json` (1200 held-out scenarios) under eleven conditions: the kinematic simulator with and without sensor noise and held-out dynamics, and MuJoCo on field terrain, mud, hillsides and actuator faults.

1. **Train the world model.** One ensemble is three models with consecutive seeds (0–2, 3–5, …). Each model trains for 5.3 h on 32 CPU cores:

   ```bash
   uv run python experiments/21_latent/train_latent.py --round 2 --config configs/train_lat_mj_c6s_t20.yaml \
       --mu real --mem 32 --segments --root runs/latent39t20 --seed 0 --hours 5.3 --cores 32
   ```

   The PPO policies used as demonstrations (`--demos`) and as planner candidates are trained with `scripts/train.py`; see the README of `experiments/10_rollout`.

2. **Evaluate.** `experiments/11_robustness/exam.sh` runs one or more systems through the chosen evaluation set under one or more conditions, and skips what is already done. For example, the final world model (three models, stop rule) in the kinematic simulator and in MuJoCo on field terrain:

   ```bash
   export EVAL=data/eval/eval_set_v13.json ROOT=runs/final39
   M=runs/latent39t20/seed_0/model.pt+runs/latent39t20/seed_1/model.pt+runs/latent39t20/seed_2/model.pt
   bash experiments/11_robustness/exam.sh 32 "base mj1" \
       "lat=t20@$M:plan=0:im=10:pick=min:veto=-12:abort=-42:collision=2:crash_k=2"
   ```

   The header of `exam.sh` lists the systems (planner rounds, classical method, MPPI, trajectory optimisation, policies) and the conditions. The commands for every system and condition of the paper are in `cluster/tasks/rev39_v13.txt`.

3. **Tables.** With the results under `runs/final39`:

   ```bash
   uv run python experiments/39_revision/figures_final.py v13   # final comparison, regimes, five segments
   uv run python experiments/39_revision/figures_mean.py         # mean ± s.d. over the ten ensembles
   ```

Training and evaluation were run on the CESGA FinisTerrae III cluster with the Slurm scripts in `cluster/`; they assume `$STORE/HeadlandRL` as the project folder and are kept as a record of how the jobs were launched.

## Layout

```
configs/                 environment and training configurations
data/eval/               fixed evaluation sets (development and test), with feasibility labels from Hybrid A*
data/libraries/          scenario libraries used to train the world model
data/references/         Hybrid A* reference manoeuvres for backplay
src/headland_rl/         the package: environment, physics, classical methods, networks
experiments/NN_name/     one folder per experiment, with README, scripts and results summary
experiments/archive/     experiments not used in the paper (kept in the repository, left out of release archives)
scripts/                 training, evaluation, evaluation sets and paper figures
cluster/                 Slurm scripts for the HPC runs
tests/                   pytest suite
docs/media/              GIFs and images
runs/                    results and trained models (not versioned)
```

## Results saved before the code was translated

The code was written in Spanish and translated to English for publication. Results and models saved before then use the old names for folders, CSV columns and JSON keys. Saved models load unchanged (`src/headland_rl/legacy.py` maps the old module, buffer and configuration names). To rename an old `runs/` folder to the new names:

```bash
uv run python scripts/migrate_legacy_runs.py runs            # dry run: shows what would change
uv run python scripts/migrate_legacy_runs.py runs --apply    # renames and writes legacy_migration.json
uv run python scripts/migrate_legacy_runs.py runs --undo     # restores the old names
```

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
