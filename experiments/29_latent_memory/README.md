# Experiment 29 · A world model with memory: identifying the vehicle by itself, without the hand-written filter

**Question:** the latent world model receives the vehicle's 4 parameters (wheelbase, maximum steering and the two time constants) from a particle filter that uses the hand-written bicycle equations. If instead it sees how the vehicle has responded over the last decisions, does it drive equally well without the filter?

**Background.** Route 1 of the analysis of 7 December 2026 (what is still hand-written in the world model), requested that day with "Yes, prepare route 1". It is the hand-written piece that weighs most.

## What is known before starting (`dev_set_v2`, `mj1` and `mj2` pooled)

| What the model knows about the vehicle | Completes (crashes) | Source |
|---|---|---|
| The true parameters (`lat4_pi`, 3 seeds) | 89.1 / 86.1 / 89.1 % (6.2 / 8.2 / 10.3 %) | experiment 23; cannot be used on a vehicle |
| The filter, trained with it (`lat5f_pi`, 3 seeds) | 82.5 / **86.4** / 90.1 % (18.6 / **10.8** / 10.0 %) | experiment 25; the reference |
| Nothing, without having been trained that way (`lat4c_pi`) | 60.0–62.2 % (20.9–28.3 %) | experiment 24; unfair bound: the model was trained seeing the true ones |
| Ensemble of 3 with the filter, without rule / with rule (`cp10` / `cp10_v4a`) | 93.1 % (8.9 %) / 91.8 % (6.1 %) | experiment 27 |

- **Today's model has no memory:** each decision looks at a single instant. It cannot deduce the vehicle from how it has been responding; that is why it depends on the filter.
- **The filter only knows what is written in it:** its equations and the effects of the unmodelled dynamics of our own simulator. MuJoCo's grip and slope are not in it.

## What is built (fixed on 7 Dec 2026, before launching)

The same as experiment 25 (small model, second batch, library `joint_c6_v1`, 3 seeds, 5.3 hours, final model) with **a single difference: where the model gets the vehicle from** (`tdmpc.py`, option `mem`).

- **The vehicle's 4 parameters are masked:** in the observation they are always 0.5. Neither true nor estimated.
- **In exchange, the encoder receives a memory of the last 32 decisions (16 s).** For each decision it stores what the sensors measured over its 5 simulator steps: how far the vehicle advanced and deviated, how much it turned, its speed and the wheel angle; plus the command issued and the gear. It is the same information the filter uses, without any equation.
- **A small recurrent network (GRU, 64) summarises the memory into 32 numbers,** which enter the encoder together with the observation. The latent dynamics, reward, value and policy do not change: imagining does not need the memory.
- **At the start of the episode the memory is empty.** The filter knows nothing at that point either.

| Variant | What it is | Vehicle labels |
|---|---|---|
| `mem` | the memory is learned only with the world-model losses | none |
| `aux` | in addition, an auxiliary head predicts the 4 true parameters from the memory (weight 1) | only in training, in simulation; not used when driving |
| `blind` | no memory and no vehicle (always 0.5), trained that way | none. It is the control: what is achieved knowing nothing |

**Neither the filter nor the bicycle model plays any part in any of the three.** The vineyard's 3 numbers still come from the map.

## What it is compared against

`dev_set_v2`, `mj1` and `mj2` pooled, exact McNemar scenario by scenario. For each variant, the main figure is that of the **median seed** by completed manoeuvres; all three are given. Usual criterion: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise.

- **Model with memory:** the variant (`mem` or `aux`) whose median seed completes the most; if the difference is under 1.5 points, `mem`, which uses no labels.
- **Q1 · Does the memory replace the filter?** (deciding) Model with memory, median seed (`lat7m_pi` or `lat7a_pi`), against `lat5f_pi` seed 1. It **replaces** it if it does not "fall short", does not complete more than 2 points fewer and does not crash in more scenarios with p < 0.05. Whether it also beats it is reported separately.
- **Q2 · Is it the memory that helps?** Model with memory against `blind` (`lat7c_pi`), median seeds, with the usual criterion.
- **Q3 · How far is it from knowing the true vehicle?** Against `lat4_pi` seed 0 (89.1 %). Descriptive.
- **Q4 · And the three models together?** The three models with memory, choosing as in experiment 27 (imagine 5 s, score of the most pessimistic): `mm10` or `ma10`, against `cp10`; and with the stopping rule computed with the fixed calculation of experiment 28 (does not set off below the score that excludes 0.7 % of its feasible episodes; abandons below the minimum score that excludes 1.4 % of its completed episodes), `_cal`, against `cp10_v4a`. Same "replaces" rule.
- **Candidate:** if the ensemble with rule replaces `cp10_v4a`, it is confirmed once on a new exam (`eval_set_v9`, seed 2036, 1 200 scenarios) against `cp10_v4a`, with the same rule (deciding), and against `round8` (reported).
- **Also given:** the error with which the auxiliary head reads the vehicle from the memory, next to the filter error; the breakdown by terrain and by scenario type (above all new vehicle and `mj2`, where the filter sees worse); the time per decision; the training curve.
- **There are no further batches.**

**Caveats written before seeing anything:**

- The memory spans 16 s and a long manoeuvre lasts longer: what came before is lost. The filter accumulates the whole episode.
- `aux` uses the true parameters as a label in training. On a real vehicle that label does not exist: only `mem` could be fine-tuned with real logs as is.
- `blind` may come out better than the 60–62 % of experiment 24, because here it is trained without seeing the vehicle and learns to drive cautiously. If the memory does not beat `blind`, it is not the memory that helps.
- Everything is still measured only in MuJoCo and with terrains of the same family as the training ones. Examining it in a physics it has not seen is the next step (route 4), not this experiment.
- Cost: 9 training runs of 5.3 hours with 32 cores (the previous experiments, 3).
- **At equal time, the variants do not perform the same number of updates.** In the functional test (12 minutes), the model with memory did 10 700 updates in the first 10 minutes, against 14 200 for experiment 25 over the same stretch (75 %): summarising the memory is costly. In exchange it collects more data (278 000 steps against 157 000), because its drivers do not carry a filter. The budget being equalised is time (5.3 hours), as always; with each result the updates and steps of each variant are given.

**Functional test (7 Dec 2026, before fixing anything else):** on CESGA, the 11 tests of `tests/test_latent.py`, a 12-minute training run with memory and auxiliary head, a short one of the blind model and two small exams (a single model and two together). Everything worked. Afterwards the only change was how the memory is computed during learning (one pass per sequence instead of four), so as not to lose half of the updates; the design and the rules were not touched.

**Launched on 7 Dec 2026** (requested with "Yes, launch them"): training runs `12424764_[0-8]` and exams `12424765_[0-10]`, chained.

## Usage

```bash
J=$(sbatch --parsable --job-name=lat29 --array=0-8 --export=ALL,TASKS=cluster/tasks/lat29_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=lat29e --array=0-10 --export=ALL,TASKS=cluster/tasks/lat29_dev.txt cluster/task_batch.sbatch
```

The models are stored in `runs/latent29/<variant>/seed_<n>/` and the exams in `runs/ensemble29/`. Tests: `tests/test_latent.py`.

## Development result (8 Dec 2026)

**In one line:** the memory replaces the hand-written filter on terrains without sensor noise (it completes as much or more and does not crash more), but **with sensor noise it breaks down**. Confirmed on the new exam (below).

**What happened on CESGA.** 8 of the 9 training runs finished correctly. The `aux` one, seed 1, was lost after 6 minutes when a node went down, and that cancelled the chained exams. On 8 December they were relaunched: the exams of the 8 models are done; `aux` seed 1 is being retrained from scratch (`12446590`) and its two exams (`lat7a_pi_s1` and `ma10`) are waiting behind it.

`dev_set_v2`, `mj1` and `mj2` pooled (1 074 feasible manoeuvres):

| Model | Completes | Crashes | Updates (thousands) |
|---|---|---|---|
| `lat7m_pi` (memory), seeds 0 / 1 / 2 | **89.1** / 84.4 / 89.6 % | **9.1** / 13.0 / 10.2 % | 278 / 332 / 345 |
| `lat7a_pi` (memory with help), seeds 0 / 2 | 88.4 / 82.9 % | 12.8 / 10.0 % | 323 / 290 |
| `lat7c_pi` (blind), seeds 0 / 1 / 2 | **81.7** / 84.4 / 80.3 % | **13.8** / 10.9 / 14.1 % | 482 / 439 / 528 |
| `lat5f_pi` seed 1 (filter, reference) | 86.4 % | 10.8 % | |
| `lat4_pi` seed 0 (true vehicle) | 89.1 % | 6.2 % | |
| `mm10` (3 with memory, no rule) | 92.6 % | 7.6 % | |
| `cp10` (3 with filter, no rule) | 93.1 % | 8.9 % | |
| **`mm10_cal`** (3 with memory, with rule) | **91.4 %** | **5.0 %** | |
| `cp10_v4a` (3 with filter, with rule; reference) | 91.8 % | 6.1 % | |
| `round8` | 81.2 % | 8.6 % | |

All training runs collected between 5.9 and 6.0 million steps in 5.2 hours.

- **Model with memory: `mem`** (median 89.1 %, seed 0). It does not depend on the missing seed: the median of `aux` cannot exceed 88.4 %.
- **Q1 · Does it replace the filter? Yes.** 89.1 % against 86.4 % (+2.7 points; 90 scenarios for and 61 against, p = 0.02) and it does not crash more (9.1 % against 10.8 %, p = 0.11).
- **Q2 · Does it use the memory? Yes.** Against the blind one: +7.4 points (127 / 47, p < 0.0001) and fewer crashes (9.1 % against 13.8 %, p < 0.0001). The blind one, trained that way, reaches 80–84 %: much more than the unfair bound of 60–62 %, as the caveat warned.
- **Q3 · Against knowing the true vehicle (description):** it completes the same (89.1 % both; 62 / 62) but crashes more (9.1 % against 6.2 %, p = 0.004).
- **Q4 · The three together:**
  - without rule, `mm10` replaces `cp10`: 92.6 % against 93.1 % (35 / 41, p = 0.57) and 7.6 % crashes against 8.9 % (p = 0.16);
  - thresholds with the fixed calculation: does not set off below 5.55 and abandons below −4.63 (the optimistic calculation gave 91.4 % and 3.8 %);
  - with rule, **`mm10_cal` replaces `cp10_v4a`**: 91.4 % against 91.8 % (40 / 44, p = 0.74) and 5.0 % crashes against 6.1 % (38 / 51, p = 0.20). In the infeasible scenarios it crashes in 11.9 % (`cp10_v4a`, 22.2 %).
- **Against `round8`** (description): `mm10_cal` completes 10.2 points more (137 / 27, p < 0.0001) and crashes less (5.0 % against 8.6 %, p = 0.0004).
- **Candidate: `mm10_cal`.** It is confirmed once on `eval_set_v9` (seed 2036), as fixed: exam `12446784` and four jobs `12446785_[0-3]` (`mm10_cal`, `cp10_v4a` and `round8` in `mj1` and `mj2`).

### The weak point: sensor noise (`mj1s`)

| Model | `mj0` | `mj1` | `mj2` | `mj1s` (with sensor noise) |
|---|---|---|---|---|
| `lat7m_pi` seed 0 | 90.5 (8.8) % | 91.1 (8.0) % | 87.2 (10.2) % | **83.1 (17.0) %** |
| `mm10` | 93.1 (7.5) % | 94.4 (6.3) % | 90.7 (8.8) % | **82.1 (18.7) %** |
| `mm10_cal` | 92.2 (5.2) % | 93.7 (3.7) % | 89.2 (6.3) % | **49.0 (4.2) %** |
| `lat5f_pi` seed 1 | 88.1 (9.0) % | 88.3 (9.3) % | 84.5 (12.3) % | 92.6 (8.7) % |
| `cp10` | 94.6 (5.2) % | 95.9 (5.8) % | 90.3 (12.0) % | 95.2 (5.5) % |
| `cp10_v4a` | 93.5 (3.7) % | 94.2 (3.2) % | 89.4 (9.0) % | 93.3 (3.0) % |

- **With sensor noise the memory loses about 10 points and crashes twice as much; with the stopping rule, it abandons half of the manoeuvres.** The models with a filter do not notice it.
- **Probable explanation (unverified):** the memory was trained without sensor noise and looks at the small advances of each tenth of a second, which noise masks. The filter is told how much noise there is.
- **The fixed rule does not capture this** (it decides with `mj1` and `mj2`), but a real vehicle has sensor noise. Even if the confirmation succeeds, **this model cannot be adopted as is**: first the memory must be trained with sensor noise, in another experiment.

## Confirmation on `eval_set_v9` (8 Dec 2026)

**In one line:** confirmed. The three models with memory and stopping rule (`mm10_cal`) replace the model from experiment 27 without using the hand-written filter: they complete the same and do not crash more.

The exam and the four jobs finished correctly. `eval_set_v9` (seed 2036; 1 200 scenarios, 1 071 feasible), `mj1` and `mj2` pooled (2 142 feasible manoeuvres out of 2 400 episodes):

| Model | Completes | Crashes | Crashes in feasible / infeasible | `mj1` | `mj2` |
|---|---|---|---|---|---|
| **`mm10_cal`** (memory) | **90.8 %** | **5.1 %** | 4.1 / 13.2 % | 93.7 (3.9) % | 87.8 (6.2) % |
| `cp10_v4a` (filter, experiment 27) | 91.1 % | 6.1 % | 4.7 / 18.2 % | 93.1 (3.8) % | 89.2 (8.4) % |
| `round8` | 84.2 % | 7.9 % | 7.7 / 9.7 % | 90.8 (4.6) % | 77.5 (11.2) % |

- **Against `cp10_v4a` (deciding): replaces.** It completes 0.4 points fewer (79 scenarios for and 87 against, p = 0.59; the margin was 2 points) and does not crash more (5.1 % against 6.1 %; 72 / 97, p = 0.06).
- **Against `round8` (reported):** it completes 6.6 points more (191 / 50, p < 0.0001) and crashes less (5.1 % against 7.9 %; 82 / 150, p < 0.0001).
- **The stopping rule:** it does not set off in 1.2 % of the feasible manoeuvres and 14.7 % of the infeasible ones; it abandons in 3.6 % and 22.1 %. That of `cp10_v4a`: 1.2 and 18.6 %; 1.8 and 25.2 %.
- **By scenario type** (completes, with crashes in brackets; `mm10_cal` / `cp10_v4a` / `round8`):
  - in distribution: 91.7 (4.4) / 94.0 (3.1) / 85.9 (7.7) %;
  - new geometry: 96.4 (2.1) / 97.5 (0.6) / 93.3 (4.2) %;
  - new vehicle: 85.0 (7.1) / 82.8 (9.8) / 77.0 (7.3) %;
  - both: 92.7 (2.1) / 92.1 (3.8) / 90.2 (3.8) %;
  - at the limit of feasibility: 83.9 (10.5) / 87.8 (14.0) / 61.7 (16.0) %.
- **`eval_set_v9` is now used.** Nothing has been touched after seeing it. The next unused exam would be `eval_set_v10` (seed 2037).

**Conclusion.** The world model no longer needs the particle filter or the bicycle equations to know which vehicle it is driving: it infers it from how it has responded over its last decisions. **But the adopted model does not change**, for two reasons:
- with sensor noise (`mj1s`, in development) this model drops to 49 %, and a real vehicle has noise;
- as since experiment 21, it is measured only in MuJoCo.

The remaining step for this route is to train the memory with sensor noise (experiment 31).

## Closing the `aux` variant (8 Dec 2026)

The repeated training of `aux`, seed 1, finished correctly (321 000 updates, 6.0 million steps), and so did its two exams. Nothing above changes.

| Model | `mj1` and `mj2` pooled | `mj1s` (with noise) |
|---|---|---|
| `lat7a_pi`, seeds 0 / 1 / 2 | 88.4 / **85.0** / 82.9 % (12.8 / 13.5 / 10.0 %) | 77.8 / 80.1 / 81.8 % (24.0 / 23.0 / 15.7 %) |
| `ma10` (3 with help, no rule) | 92.2 % (7.1 %) | 84.2 % (16.5 %) |
| `mm10` (3 without help, no rule) | 92.6 % (7.6 %) | 82.1 % (18.7 %) |

- **The model with memory is still `mem`:** the median of `aux` is 85.0 %, below the 89.1 % of `mem`. The vehicle labels do not help driving.
- **The three together, the same with help as without it:** `ma10` 92.2 % against `mm10` 92.6 % (36 / 40, p = 0.73), same crashes.
- **The auxiliary head reads the vehicle well without noise and badly with noise** (median error over the 4 parameters, normalised): 0.05–0.06 in `mj1` and `mj2`, against 0.09–0.11 for the filter; with sensor noise it rises to 0.14, while the filter stays at 0.08. It points to the same thing as the weak point above: noise spoils what the memory extracts from the motion.
