# Experiment 22 · The full-size latent model, on a GPU

**Question:** does the latent world model from experiment 21, with a network the size of the published TD-MPC2 (512-wide layers instead of 128), drive better in MuJoCo than the small one, and does it catch up with the planner using the hand-written model?

**Background.** Experiment 21 closed with "falls short" (70 % against 81–87 % for round eight) and no third batch. Its model was small because of the installation (CPU-only torch). On 1 December it was confirmed that the account can use an A100, and training was adapted. Training requested on 1 December 2026.

## What is trained (fixed on 1 Dec 2026, before launching)

The same code as experiment 21 (`experiments/21_latent/`), with the settings of its second batch (decide every 0.5 s, residual dynamics, terminal states weighted 5) and only two differences:

- **Size:** latent and layers of 512 (`--width 512`). Everything else is unchanged: 3 value networks, 256 samples and 4 iterations when planning, horizon 3.
- **Where it learns:** on an A100 (`--device cuda`). This gives 30 drivers instead of 24 (26 plan, 3 start with demonstrations and 1 evaluates).

- **Budget:** 3 seeds; each one a 5.3-hour job. The final model is examined.
- **Known in advance:** planning with the large network costs 3–4 times more per decision, so in those 5.3 hours about a third of the second batch's data will be collected (about 2 million decisions against 6), with about 3 times more updates per sample. The comparison is at equal wall-clock time, not equal data.
- **Only extension allowed,** the same rule as experiment 21: if on the evaluation driver's curve the last hour beats the previous one by more than 3 points (mean of the three seeds), it is extended once with another identical job, on all three seeds.
- **There is no second batch** with other settings within this experiment.

## What it is compared against

Development set `dev_set_v2` (537 feasible out of 600), conditions `mj0`, `mj1`, `mj2` and `mj1s`. Scenario-by-scenario comparisons (exact McNemar), pooling `mj1` and `mj2`, with each model's median seed by completed manoeuvres.

| Name | What it is | Status |
|---|---|---|
| `lat3_plan` | the large model planning | new, 3 seeds |
| `lat3_pi` | its policy alone | new, the same 3 seeds |
| `lat2_plan`, `lat2_pi` | those from experiment 21, second batch | already measured |
| `oct_nocorr`, `round8`, `ppo_mj` | those from experiments 20 and 21 | already measured |

The criterion is the same for all three questions: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise. Whether it crashes less or more is reported separately.

- **Q1 · Does size help?** The better of `lat3_plan` and `lat3_pi` (by completed manoeuvres of its median seed) against the better of `lat2_plan` and `lat2_pi`, which is `lat2_pi` (72.7 %).
- **Q2 · Does it catch up with the hand-written model?** That same model against `round8` and against `oct_nocorr`.
- **Q3 · Does imagining while driving help, now that the model is larger?** `lat3_plan` against `lat3_pi`, same seed (the median of `lat3_plan`). In experiment 21 it did not.
- **Breakdown by scenario type** (`id`, `ood_geometry`, `ood_dynamics`, `ood_joint`): always reported, as a description. In experiment 21 the failure was in unseen vineyards; we look at whether that changes, with no decision rule.
- **If Q2 comes out "beats",** it is confirmed once on `eval_set_v3` with `mj1` and `mj2` (not used with this physics) and the same criterion.

**Advantages of the latent model,** the same as in experiment 21: it is trained in MuJoCo, receives the vehicle's true parameters and has demonstrations.

## Result (1 Dec 2026)

**In one line:** the large model does not improve on the small one; at equal wall-clock time it ends up somewhat below, and it remains far from the planner with the hand-written model.

All three training runs finished correctly (5 h 18 min each), and so did the exams. `dev_set_v2`, `mj1` and `mj2` pooled, feasible manoeuvres completed and, in brackets, scenarios with a crash:

| Model | Seed 0 | Seed 1 | Seed 2 | Median |
|---|---|---|---|---|
| `lat3_plan` (large, planning) | 64.1 % (25.6 %) | 62.3 % (27.4 %) | 62.2 % (24.1 %) | 62.3 % |
| `lat3_pi` (large, policy alone) | 66.3 % (19.4 %) | 68.8 % (19.6 %) | 71.1 % (16.8 %) | 68.8 % |
| `lat2_plan` (small, planning) | 70.9 % | 67.2 % | 69.7 % | 69.7 % (20.7 %) |
| `lat2_pi` (small, policy alone) | 73.5 % | 72.7 % | 72.3 % | 72.7 % (16.8 %) |
| `round8` / `oct_nocorr` | | | | 81.2 % (8.6 %) / 87.0 % (7.9 %) |

The better of the two new ones is `lat3_pi` (median seed, seed 1).

- **Q1 · Does size help? Falls short, and crashes more.** `lat3_pi` against `lat2_pi`: −3.9 points (28 scenarios for, 70 against, p = 0.00003); crashes 19.6 % against 16.8 % (p = 0.011).
- **Q2 · Does it catch up with the hand-written model? Falls short, and crashes more.** Against `round8`, −12.4 points (p < 0.0001) and crashes 19.6 % against 8.6 %; against `oct_nocorr`, −18.2 points and 19.6 % against 7.9 %. Nothing is confirmed on `eval_set_v3`, which remains unused with MuJoCo.
- **Q3 · Does imagining while driving help? No.** `lat3_plan` against `lat3_pi`, seed 1: −6.5 points (33 / 103, p < 0.0001) and more crashes (27.4 % against 19.6 %). Planning costs more than in experiment 21 (there −2.6).

**Breakdown by scenario type** (descriptive, `lat3_pi` seed 1):

| Type | `lat3_pi` | `lat2_pi` | `round8` | `oct_nocorr` |
|---|---|---|---|---|
| `id` (vineyards like the training ones) | 93.3 % | 92.9 % | 80.0 % | 85.8 % |
| `ood_geometry` (unseen vineyards) | 46.2 % | 55.9 % | 93.7 % | 98.3 % |
| `ood_dynamics` (unseen vehicles) | 76.3 % | 78.1 % | 70.1 % | 80.8 % |
| `ood_joint` (both) | 48.7 % | 52.1 % | 89.0 % | 92.8 % |
| `feasibility_edge` (at the limit of feasibility) | 82.3 % | 90.6 % | 61.5 % | 63.5 % |

- The pattern from experiment 21 repeats: on familiar ground the latent model beats the hand-written model (+13.3 points against `round8`, +7.5 against `oct_nocorr`, and also in the edge scenarios), and it collapses in unseen vineyards (46 % against 94–98 %, with crashes in 41 %).
- Size does not fix that: the loss against the small one is precisely in unseen vineyards (−9.7 points, 1 / 24) and in the edge scenarios (−8.3); on familiar ground and with unseen vehicles there is no difference.

**Training curve** (evaluation driver, training scenarios): 87 %, 87 % and 86 % in the last hour (second batch of experiment 21: 91–95 %). Data collected: 1.65–1.68 million steps against 5.9–6.1 (28 %, as expected), with 0.83–1.0 million updates against 0.52–0.55.

**Extension rule: no extension was made, but the written rule admits two readings and they give different results.**

- With the last hour of the curve against the previous hour (the last 60 minutes, as "the last hour" was measured to decide the second batch of experiment 21): 86.9 % against 84.9 %, +2.0 points. Does not apply.
- With complete clock hours (hour 4 to 5 against hour 3 to 4, as in the curve table): 86.9 % against 83.7 %, +3.3 points. Would apply.
- Each stretch has about 230 episodes per seed, so a 2–3 point difference is within the noise. The rule should have fixed the exact stretch. Left for decision; an extension would be another 16 A100 hours.

**Interpretation** (after the fact, not fixed in advance): at equal time, the large network collects 28 % of the data, and that weighs more than its capacity. The limit of the latent model does not seem to be size but the variety of vineyards it is trained on: it memorises the familiar better and generalises worse.

## What exactly fails to generalise (post-hoc analysis, 1 Dec 2026)

Not fixed in advance; this is a description with the exams already done. The "unseen" vineyards fall outside the training range in one or more of three ways: wider row (more than 3.2 m), wider headland (more than 10 m) or skipping 5–6 rows (at most 4 in training). Splitting `ood_geometry` by which of them it is (`mj1` and `mj2` pooled, feasible manoeuvres completed and scenarios with a crash):

| What is out of range | `lat3_pi` | `lat2_pi` | `oct_nocorr` |
|---|---|---|---|
| Only the row, wider (n = 44) | 93 % (2 %) | 98 % (2 %) | 95 % (5 %) |
| Only the headland, wider (n = 34) | 91 % (6 %) | 100 % (6 %) | 100 % (3 %) |
| Only the skip, 5–6 rows (n = 30) | 7 % (87 %) | 20 % (60 %) | 93 % (7 %) |
| Skips 5–6 rows, with anything else (n = 126) | 3 % (76 %) | 18 % (53 %) | 98 % (2 %) |
| Skips 4 or fewer, with row or headland out of range (n = 112) | 95 % (3 %) | 99 % (3 %) | 98 % (3 %) |

- **There is a single failure: skipping more rows than it has practised.** With wider rows or headlands the latent model performs like the planner with the hand-written model. The same happens in `ood_joint` (6 % with 5–6 rows, 86 % with 4 or fewer).
- **Why there:** the goal is further away than in any training manoeuvre, so the network receives values it has never seen, and in addition the number of rows reaches it clipped to 4 (`clip_privileged`). The planner imagines with the real geometry and does not depend on having seen it.
- The large model is worse than the small one precisely in that group (3 % against 18 %).

## Usage

```bash
# CESGA: train (3 seeds, one A100 and 32 cores each) and examine
sbatch --job-name=lat22 --array=0-2 --export=ALL,ARGS="--round 2 --width 512 --root runs/latent22 --hours 5.3" cluster/latent_gpu.sbatch
sbatch --job-name=lat22e --array=0-5 --export=ALL,TASKS=cluster/tasks/lat22_dev.txt cluster/task_batch.sbatch
uv run python experiments/21_latent/analyse.py --round 3 --curve
```

The models are stored in `runs/latent22/seed_<n>/` and the exams in `runs/latent21/lat3_*_s<n>/<condition>/exam_dev_set_v2/`, next to those of experiment 21.
