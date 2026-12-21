# Experiment 21 · A latent world model with a value function, trained in another physics engine

**Question:** does a world model learned end to end, which imagines in a latent space (TD-MPC2 style), drive better in MuJoCo than the planner that imagines with the hand-written model?

**Where it comes from.** It is line 3 of the review of 25 November ("experiment 04 done properly"), requested on 30 November. Experiment 20 showed that in MuJoCo the best model collides in 4–12 % of the scenarios and that there is room there for a learned model. What is missing is the comparison a reviewer would ask for: a standard latent world model.

## What is built (`tdmpc.py`)

A small version of TD-MPC2 [TDMPC2], for CPU (on CESGA the project has no GPU-enabled torch):

- **Encoder:** the observation (12 numbers of the vehicle and goal, plus the 7 true parameters of the vehicle and vineyard) is mapped to a latent state of 128 numbers.
- **Latent dynamics:** predicts the next latent from the latent and the command.
- **Reward, episode end and value:** three heads on the latent. The value ("how much will be gained from here") is an ensemble of 3 networks.
- **Policy:** proposes commands from the latent.
- **Everything is trained jointly,** without reconstructing the observation: the predicted latent must match that of the next step, and reward, termination and value must be predictable from it.
- **While driving it plans in the latent space (MPPI):** it imagines 3 steps (0.3 s) with 256 command sequences, 16 of them proposed by the policy, and beyond those 3 steps it uses the value. This is what experiment 04 lacked, which looked 2 s ahead with neither value nor policy.
- **What it lacks:** neither the bicycle model, nor the filter, nor the 80 policies, nor the geometric collision check. It has to learn that a command leads to a collision.

Sizes relative to the published TD-MPC2: latent 128 (512), layers of 128 (512), 3 value networks (5), 256 samples and 4 iterations when planning (512 and 6). The horizon (3) and the remaining settings are the published ones. The discount is 0.995, that of the PPO policies.

## How it is trained (`train_latent.py`)

- **Where:** in MuJoCo, with the same 1,936 training scenarios as `E_pert` (`joint_v1`), its same reward and unmodelled dynamics at level 0.5 (here only the delay and the dead band act). The terrain is drawn in each episode between level 0 and 2 (`terrain_range`).
- **Who collects data** (32 cores: 8 for learning and 24 drivers):
  - 20 drivers plan with the current model. Half of their episodes start at the exit and the other half at a random point of the guide path, so that they see the end of the manoeuvre early;
  - 3 demonstration drivers: an `E_pert` policy (that of a random seed in each episode) with noise, in MuJoCo. Each gives 150,000 steps and then switches to planning like the rest (without that cap, being much faster, their data would be three out of every four);
  - 1 evaluation driver: plans without noise from the real exit. It gives the learning curve.
- **Budget, fixed in advance:** 3 seeds; each one, a 5.3-hour job (about 5 million steps; a PPO policy uses 10 million). The final model is examined, without choosing among intermediate points.
- **Only extension allowed:** if, in the evaluation driver's curve, the last hour beats the previous one by more than 3 points, it is extended once with another identical job, for all three seeds.
- **If it does not learn** (less than 10 % of manoeuvres completed in the curve at the end): a single further batch is allowed, with the changes written here before launching it.

## What it is compared with (fixed on 30 Nov 2026, before training)

Development set `dev_set_v2` (537 feasible out of 600), conditions `mj0`, `mj1`, `mj2` and `mj1s` of experiment 20. Scenario-by-scenario comparisons (exact McNemar).

| Name | What it is | Status |
|---|---|---|
| `lat_plan` | the latent model planning | new, 3 seeds |
| `lat_pi` | its policy alone, without planning | new, the same 3 seeds |
| `ppo_mj` | a single PPO policy fine-tuned in MuJoCo: `E_pert` with 5 million more steps (`E_pert_mj`) | new, 3 seeds |
| `fpert`, `classical`, `oct_nocorr`, `round8` | those of experiment 20, not retrained | already measured |

For each new model, the main figure is that of the **median seed** by manoeuvres completed pooling `mj1` and `mj2`; the other two are also given.

- **Q1 · Does it beat the planner with the hand-written model?** Pooling `mj1` and `mj2`, `lat_plan` against `round8` (the best model) and against `oct_nocorr` (the best one in MuJoCo):
  - **beats** if it completes at least 1.5 more points with p < 0.05 and does not collide in more scenarios with p < 0.05;
  - **falls short** if it completes less with p < 0.05;
  - **ties** otherwise. Whether it collides less or more is reported separately.
- **Q2 · Does imagining in the latent space contribute?** "Yes" if `lat_plan` completes at least 1.5 more points than `lat_pi` (same seed, the median one) with p < 0.05 pooling `mj1` and `mj2`, or collides in fewer scenarios with p < 0.05.
- **Q3 · Does the world model contribute compared with model-free learning in the same physics?** The same, `lat_plan` against `ppo_mj`.
- **If Q1 is "beats",** it is confirmed once on `eval_set_v3` with `mj1` and `mj2` (not used with this physics) and the same criterion.

**Advantages given to the latent model, to bear in mind when reading the result:**

- it is trained in MuJoCo, with terrains of the same family as those of the exam; the eighth round and its policies have not seen this physics;
- it receives the true vehicle parameters (wheelbase, maximum steering, time constants); the eighth round estimates them while driving;
- it has demonstrations from already-trained policies.

That is why a "falls short" would be a firm result, and a "beats" would have to be read together with `ppo_mj`, which has the first two advantages and starts from an already-trained policy.

**What is not done here:** a latent model with perception (line 4), or keeping the physics and learning only the residual with MuJoCo data (to be decided).

## Second batch (changes fixed on 30 Nov 2026, before launching it and before examining the first)

**Why.** At 3.5 hours the first batch completed 5–10 % of the manoeuvres of its curve, with no trend. Diagnosis with the weights and recent episodes of seed 1 (not with the development set):

- **the model does not predict the motion:** its one-step error (0.00029) is equal to or worse than "nothing changes" (0.00025). In 0.1 s the vehicle moves 8 cm at most;
- **it does not foresee the endings:** for an arrival (+100) it predicts +3; for a collision (−42), between −1 and −3.5; and it gives them an episode-end probability of 0.14–0.27;
- **the planner reverses direction in 19 % of the steps** (the demonstrations, in 2 %): the vehicle spends 52 % of the time stopped and most episodes end by timeout.

**It is launched only if** the first batch ends below 10 % (mean of the three seeds in the last hour of the curve), as fixed. The first batch is examined anyway and reported as is.

**Launched on 30 Nov 2026.** The first batch ended with 9.2 %, 8.6 % and 10.5 % in the last hour of the curve (seeds 0, 1 and 2; 141, 139 and 153 episodes): mean 9.4 %, below 10 %. It is a narrow margin: with seed 2 alone it would not have been launched.

**The three changes** (`--round 2` in `train_latent.py`; everything else the same):

1. **Decide every 0.5 s instead of every 0.1 s.** Each command is held for 5 simulator steps (`action_repeat=5`), in training and while driving. The model learns 0.5 s transitions (up to 40 cm), the horizon of 3 decisions becomes 1.5 s and a gear change (1 s stopped) fits within what is imagined. It is the same period with which the eighth round decides. The discount per decision is 0.995⁵ = 0.975. The demonstrations are also given this way (the `E_pert` policy decides every 0.5 s).
2. **The dynamics predicts the change, not the whole state** (`residual`): the next latent is the current one plus a correction, and starts out as "nothing changes".
3. **Endings weigh 5 times more** in the reward loss and in the episode-end loss (`w_end=5`).

- **Budget:** the same. 3 seeds, one 5.3-hour job each, final model.
- **Demonstrations:** 60,000 decisions per demonstration driver (300,000 simulator steps; in the first batch, 150,000).
- **Names:** `runs/latent21b/`, models `lat2_plan` and `lat2_pi`. Questions Q1–Q3 and their thresholds do not change; they are answered with the batch with the better training curve (the second, if it beats the first in the last hour of the curve), and both are reported.
- **There will be no third batch** within this experiment.

## Result of the first batch (30 Nov 2026)

`dev_set_v2`, 537 feasible. Feasible manoeuvres completed and, in brackets, scenarios with a collision. `mj1` and `mj2` pooled.

| Model | Seed 0 | Seed 1 | Seed 2 | Median |
|---|---|---|---|---|
| `lat_plan` | 9.0 % (31.4 %) | 4.5 % (17.0 %) | 0.7 % (39.9 %) | **4.5 % (17.0 %)** |
| `lat_pi` | 0.7 % (62.8 %) | 1.2 % (65.8 %) | 0.7 % (38.8 %) | 0.7 % (38.8 %) |
| `ppo_mj` | 55.3 % (44.2 %) | 58.2 % (44.6 %) | 56.3 % (44.6 %) | 56.3 % (44.6 %) |
| `classical` | | | | 49.7 % (44.5 %) |
| `fpert` | | | | 60.8 % (39.8 %) |
| `oct_nocorr` | | | | 87.0 % (7.9 %) |
| `round8` | | | | 81.2 % (8.6 %) |

The per-condition table comes from `analyse.py`. All four conditions give the same for `lat_plan`.

- **Q1: falls short, and collides more.** Against `round8`, −76.7 points (2 scenarios in favour, 826 against; p ≈ 0) and collisions 17.0 % against 8.6 % (p = 5·10⁻¹⁰). Against `oct_nocorr`, −82.5 points and 17.0 % against 7.9 %.
- **Q2: yes.** Planning, it completes 3.3 more points than its policy alone (41 / 6, p = 2·10⁻⁷) and collides in 17 % instead of 66 %. The policy alone is useless: it almost always collides.
- **Q3: "yes" according to the written rule, but it is not an advantage.** It collides in fewer scenarios than `ppo_mj` (17 % against 45 %, p ≈ 0), and the rule gave the "yes" on that basis. It completes 51.9 points less (3 / 560): it collides less because it hardly moves forward. The rule should also have required not completing less; it is left as it was and stated here.
- **The seeds do not agree:** 9.0 %, 4.5 % and 0.7 %, with similar training curves (8–11 % in the last hour). The curve is measured on the training scenarios, easier on average than the development ones.
- **Extension:** not applicable. The last hour of the curve does not beat the previous one by 3 points (11 %, 10 % and 12 % between hours 4 and 5; 8 %, 10 % and 11 % afterwards).
- **Incidentally, `ppo_mj`:** fine-tuning `E_pert` in MuJoCo with the privileged state does not improve on `fpert`, which has not seen that physics (−4.5 points, p = 0.004; it collides more, p = 0.0004). It is 25 points below `round8`.
- **Cost:** 58 ms per decision on one core.

**Reading.** With this budget and this size, a standard latent model trained in the exam's own physics, with the true parameters and with demonstrations, does not learn the manoeuvre. The diagnosis is in the previous section. The second batch will tell whether it was a matter of the decision period.

## Result of the second batch (30 Nov 2026) and final answer

**Training curve** (last hour, training scenarios): 95 %, 93 % and 91 % for the three seeds (first batch: 9 %). The questions are answered with this batch, as fixed. No extension applies (the last hour does not beat the previous one by 3 points).

`dev_set_v2`, 537 feasible. Feasible manoeuvres completed and, in brackets, scenarios with a collision.

| Model | `mj0` | `mj1` | `mj2` | `mj1s` | `mj1` and `mj2` |
|---|---|---|---|---|---|
| `lat2_plan`, seed 0 | 70.2 % (18.8 %) | 73.4 % (16.0 %) | 68.5 % (21.2 %) | 72.8 % (18.5 %) | 70.9 % (18.6 %) |
| `lat2_plan`, seed 1 | 68.3 % (18.7 %) | 68.9 % (20.7 %) | 65.5 % (23.3 %) | 68.7 % (19.2 %) | 67.2 % (22.0 %) |
| `lat2_plan`, seed 2 (median) | 70.4 % (20.2 %) | 70.0 % (19.8 %) | 69.5 % (21.5 %) | 71.3 % (20.8 %) | **69.7 % (20.7 %)** |
| `lat2_pi`, seed 0 | 73.2 % (14.3 %) | 74.3 % (14.5 %) | 72.6 % (17.3 %) | 76.7 % (14.0 %) | 73.5 % (15.9 %) |
| `lat2_pi`, seed 1 | 73.9 % (13.8 %) | 73.9 % (14.7 %) | 71.5 % (18.8 %) | 74.7 % (14.3 %) | 72.7 % (16.8 %) |
| `lat2_pi`, seed 2 | 73.7 % (13.2 %) | 73.7 % (13.3 %) | 70.9 % (15.7 %) | 75.4 % (13.7 %) | 72.3 % (14.5 %) |
| `ppo_mj` (median) | 59.4 % (41.7 %) | 58.7 % (42.5 %) | 54.0 % (46.7 %) | 59.2 % (42.3 %) | 56.3 % (44.6 %) |
| `oct_nocorr` | 90.9 % (3.8 %) | 90.9 % (4.8 %) | 83.1 % (11.0 %) | 92.0 % (3.0 %) | 87.0 % (7.9 %) |
| `round8` | 89.9 % (4.2 %) | 88.8 % (5.2 %) | 73.6 % (12.0 %) | 92.7 % (2.0 %) | 81.2 % (8.6 %) |

- **Q1: falls short, and collides more.** Against `round8`, −11.5 points (96 / 219, p = 3·10⁻¹²) and collisions 20.7 % against 8.6 % (p = 2·10⁻¹⁸). Against `oct_nocorr`, −17.2 points (p = 2·10⁻²⁷) and 20.7 % against 7.9 %. In `mj2`, the hardest condition, the difference with `round8` in manoeuvres is not significant (−4.1 points, p = 0.12), but it collides more (p = 5·10⁻⁶). It is not confirmed on `eval_set_v3`, which remains unused with this physics.
- **Q2: no.** Planning, it completes 2.6 points less than its policy alone (46 / 74, p = 0.013) and collides more (20.7 % against 14.5 %, p = 10⁻⁷). This holds for all three seeds. In the first batch it was the other way round, with a model that did not work.
- **Q3: yes, and this time genuinely.** +13.4 points over `ppo_mj` (202 / 58, p = 8·10⁻²⁰) and half the collisions (20.7 % against 44.6 %). With its policy alone, +16 points and a third of the collisions.
- **The seeds agree:** 67–71 % planning, 72–74 % with the policy alone.
- **From the curve to the exam there is a 23-point drop** (93 % on the training scenarios, 70 % on the development ones). The cause is in the next section: the vineyards that do not resemble the training ones.

**Reading.**

- **The decision period was the cause.** Deciding every 0.5 s, the same method with the same budget goes from 4.5 % to 70 %. How much is due to each of the three changes cannot be separated: they were made at once.
- **It is the best model learned end to end in MuJoCo:** it beats `ppo_mj` (56 %), `fpert` (61 %) and the classical planner (50 %), with half the collisions of all three.
- **It does not reach the planner with the hand-written model,** even with the three advantages it was given. It is 11–17 points behind and, above all, the collisions: 21 % against 8 %.
- **What contributes is model-based training, not imagining while driving.** Its policy alone is better than the latent planner and costs much less per decision.

## Where the drop between training and exam comes from (post-hoc analysis, not fixed in advance)

The development set has six scenario types. Only `id` and `nominal` resemble the training ones; the rest have vineyards, vehicles or both outside what was seen in training. Feasible manoeuvres completed and, in brackets, scenarios with a collision (`mj1` and `mj2` pooled):

| Model | `id` (240) | `ood_geometry` (238) | `ood_dynamics` (224) | `ood_joint` (236) | `feasibility_edge` (96) | `nominal` (40) |
|---|---|---|---|---|---|---|
| `lat2_plan`, seed 0 | 90.8 % (5 %) | 58.8 % (25 %) | 73.7 % (20 %) | 52.5 % (22 %) | 78.1 % (24 %) | 100 % (0 %) |
| `lat2_plan`, seed 1 | 91.7 % (5 %) | 49.2 % (30 %) | 75.0 % (17 %) | 49.6 % (30 %) | 63.5 % (34 %) | 97.5 % (2 %) |
| `lat2_plan`, seed 2 (median) | 89.6 % (8 %) | 59.2 % (19 %) | 70.1 % (20 %) | 53.8 % (22 %) | 71.9 % (42 %) | 100 % (0 %) |
| `lat2_pi`, seed 2 | 87.9 % (5 %) | 63.4 % (23 %) | 75.0 % (15 %) | 55.9 % (22 %) | 79.2 % (8 %) | 97.5 % (2 %) |
| `ppo_mj`, seed 2 | 66.7 % (30 %) | 50.0 % (47 %) | 63.4 % (37 %) | 46.6 % (45 %) | 41.7 % (75 %) | 85.0 % (15 %) |
| `fpert` | 63.3 % (35 %) | 77.3 % (15 %) | 57.1 % (45 %) | 51.3 % (32 %) | 44.8 % (78 %) | 62.5 % (38 %) |
| `oct_nocorr` | 85.8 % (8 %) | 98.3 % (2 %) | 80.8 % (7 %) | 92.8 % (4 %) | 63.5 % (19 %) | 82.5 % (18 %) |
| `round8` | 80.0 % (10 %) | 93.7 % (4 %) | 70.1 % (10 %) | 89.0 % (5 %) | 61.5 % (12 %) | 77.5 % (22 %) |

- **There is no difference between driving in training and in the exam.** In `id` it completes 90–92 %, the same as its curve (91–95 %).
- **The drop is generalisation to unseen vineyards.** In `ood_geometry` and `ood_joint` it falls to 50–59 % and collides in 19–30 %; the eighth round stays at 89–98 %. There it loses 35–39 points (p < 10⁻¹⁹).
- **With unseen vehicles it holds up better:** in `ood_dynamics` it ties with `round8` in manoeuvres (27 / 27), though it collides more (p = 0.004), and is 10.7 points below `oct_nocorr`.
- **In what resembles training it beats `round8`:** in `id`, +9.6 points (31 / 8, p = 0.0003) without colliding more (13 / 19, p = 0.38). Against `oct_nocorr`, +3.8 points, not significant (18 / 9, p = 0.12).
- **Caution:** the breakdown was looked at after seeing the result, with the median seed for the comparisons. It serves to explain the drop, not as a confirmed result. Q1 does not change.

## Usage

```bash
# CESGA: train (3 seeds, 32 cores each) and the control PPO policy
sbatch --job-name=lat21 --array=0-2 --export=ALL,TASKS=cluster/tasks/lat21_train.txt cluster/task_batch.sbatch
sbatch --job-name=ppo21 --array=0-2 --export=ALL,COND=E_pert_mj,NO_EXAM=1 cluster/train.sbatch
# exam and analysis
sbatch --job-name=lat21e --array=0-8 --export=ALL,TASKS=cluster/tasks/lat21_dev.txt cluster/task_batch.sbatch
uv run python experiments/21_latent/analyse.py
```

The models are stored in `runs/latent21/seed_<n>/` and the exams in `runs/latent21/<model>/<condition>/exam_dev_set_v2/`.

## With a GPU (prepared on 1 Dec 2026, not yet trained)

The small model size was due to the installation (CPU-only torch), not to CESGA, which has nodes with A100s. Training now supports both:

- `--device cuda` (or `auto`): the learner runs on the GPU. The drivers stay on CPU, and the published weights and the final `model.pt` are saved for CPU, so the exam does not change.
- `--width 512`: size of the latent and the layers (128 by default; 512 is that of the published TD-MPC2).
- Without these options everything runs exactly as in the two batches.

```bash
# CESGA: uses the separate .venv_gpu environment (torch with CUDA) and requests an A100
sbatch --array=0-2 --export=ALL,ARGS="--round 2 --width 512 --root runs/latent21c --hours 5.3" cluster/latent_gpu.sbatch
```

**9-minute test** (A100, second batch, width 512, 30 drivers): it runs from start to finish and leaves a loadable `model.pt`.

| | Second batch (CPU, width 128) | Test with A100 (width 512) |
|---|---|---|
| Updates per second | 29 | 45–49 |
| Decisions per second per planning driver | about 14 | about 4 |

- **The learner is no longer the bottleneck; driving is.** Planning with the large network on one core costs about 3–4 times more per decision, so in 5.3 hours about 2 million decisions would be collected instead of 6.
- **The learner is limited by the CPU, not the GPU** (`profile_learner.py`). An update takes 12–13 ms with layers of 128 and of 512, and the A100 only works for 4–6 of them: the rest is Python launching about 600 small operations. The ceiling with this code is about 79 updates per second without drivers (on CPU with 8 threads and layers of 512, 11). The 340 of the synthetic test were not a fair reference: it did far fewer operations per update.
- **Two tweaks that do not change the picture:** Adam in a single operation per step (from 74 to 79) and reading only the new data files. With them the 9-minute test goes from 24,229 to 26,308 updates (+9 %). Checking the timestamps of all files, which looked like a brake, was not (0.01 s).
- **To go faster** the update would have to be compiled (`torch.compile`) or larger batches used, which the GPU handles almost for free. Not done: what limits training is driving.
- The test figures include start-up; they are indicative.

**Before launching training like this** the question and the rule must be written here, and it must be known whether GPU use has a cost or a quota for the group.

## References

- [TDMPC2] Hansen, Su and Wang, "TD-MPC2: Scalable, Robust World Models for Continuous Control", ICLR 2024.
