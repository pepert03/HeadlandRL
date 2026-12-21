# Experiment 31 · The world model's memory, trained with sensor noise

**Question:** the world model with memory (experiment 29) replaces the hand-written filter, but it breaks down when the sensors are noisy. If it is trained with sensor noise, does it cope with the noise without losing what it already did without it?

**Background.** It is the step left pending by experiment 29 (8 Dec 2026) before its model could be considered for adoption. Requested that day with "Meanwhile, prepare the experiment with sensor noise".

## What is known before starting (`dev_set_v2`, manoeuvres completed and, in brackets, crashes)

| Model | Memory? | `mj1` (no noise) | `mj1s` (with noise) |
|---|---|---|---|
| `lat7m_pi` (memory, experiment 29), seeds 0 / 1 / 2 | yes | 91.1 / 84.0 / 92.9 % (8.0 / 11.8 / 8.8 %) | **83.1 / 81.2 / 77.3 %** (17.0 / 20.5 / 23.7 %) |
| `lat7c_pi` (blind, experiment 29), seeds 0 / 1 / 2 | no | 83.2 / 86.0 / 82.7 % (12.2 / 8.7 / 11.2 %) | 82.5 / 87.5 / 82.3 % (14.8 / 9.3 / 12.3 %) |
| `lat4_pi` seed 0 (true vehicle) | no | 91.1 % (4.2 %) | 91.2 % (5.7 %) |
| `lat5f_pi` seed 1 (filter) | no | 88.3 % (9.3 %) | 92.6 % (8.7 %) |
| `mm10` (3 with memory, no rule) | yes | 94.4 % (6.3 %) | **82.1 %** (18.7 %) |
| `mm10_cal` (3 with memory, with rule) | yes | 93.7 % (3.7 %) | **49.0 %** (4.2 %) |
| `cp10_v4a` (3 with filter, with rule; experiment 27) | no | 94.2 % (3.2 %) | 93.3 % (3.0 %) |

- **The noise enters through the memory.** The models without memory, trained the same way and also without noise, do not notice it. Those with memory lose between 3 and 16 points and crash twice as much. Looked at on 8 Dec with the exams of experiment 29; it is not a proof, but it points to where the problem is.
- **Why it is plausible.** The memory looks at how far the vehicle advanced in each tenth of a second: at most 8 cm. The position noise is 2 cm per measurement, so the difference between two measurements jitters by about 3 cm. A model that never saw that jitter believes it.
- **Why the stopping rule abandons half.** The score with which the model sees itself sinks mid-manoeuvre. In the manoeuvres `mm10` completes, the minimum score has a median of 26.9 without noise and −0.4 with noise; the rule abandons below −4.6. At the start (empty memory) the score does not change: 31.5 and 31.6.
- **The exams' noise:** white, independent in each measurement. Level 1: 2 cm in position, 0.3° in heading, 0.02 m/s in speed and 0.3° in the wheel angle (`NOMINAL_SENSOR`, `envs/held_out.py`).

## What is built (fixed on 8 Dec 2026, before launching)

The same as the `mem` variant of experiment 29 (memory of 32 decisions, no vehicle labels, small model, second batch, library `joint_c6_v1`, 3 seeds, 5.3 hours, final model) with **a single difference: it is trained with sensor noise.**

- **The noise level is drawn in each episode between 0 and 2** (0 = no noise; 1 = the exam's; 2 = double). This way it sees clean and noisy episodes, and does not learn one specific level.
- **The model is not told how much noise there is.** It has to notice it itself. The filter of experiment 27 is told.
- **Nothing else changes:** not the network, the memory, or what it receives. No hand-written filtering is added.
- **In the code:** `sensor_range` in the simulator (`HeadlandTurnEnv`) and in `configs/train_lat_mj_c6s.yaml`. Without it, everything behaves as before. The exams override it and set the appropriate level.

| Name | What it is |
|---|---|
| `lat9s_pi` (seeds 0–2) | each model alone, with its policy |
| `ss10` | the 3 together, as in experiment 27 (imagine 5 s, score of the most pessimistic), without stopping rule |
| `ss10_cal` | `ss10` with the stopping rule |

Neither the filter nor the bicycle model plays any part. The vineyard's 3 numbers still come from the map (experiment 30 looks at that separately).

## Rules (fixed on 8 Dec 2026, before launching)

- **How it is measured:** `dev_set_v2` (600 scenarios, 537 feasible), scenario by scenario (exact McNemar). **Two blocks, each separately:**
  - **without noise:** `mj1` and `mj2` pooled (1 074 feasible manoeuvres), as in experiments 23–29;
  - **with noise:** `mj1s` (537 feasible manoeuvres).
- **"Replaces"** (as in experiment 29): does not complete fewer with p < 0.05, is not more than 2 points below and does not crash more with p < 0.05.
- **Which model represents the three:** the median seed by completed manoeuvres, summing `mj1`, `mj2` and `mj1s`. All three are given.
- **Q1 · Does the memory cope with the noise?** Two comparisons of the model alone:
  - against itself, same scenarios with and without noise (`mj1s` against `mj1`): it **copes** if with noise it "replaces" itself without noise;
  - against `lat7m_pi` seed 0 (experiment 29) on `mj1s`, with the usual criterion (beats: at least 1.5 points more with p < 0.05 and without crashing more with p < 0.05).
- **Q2 · Does it cost anything without noise?** Against `lat7m_pi` seed 0 in the no-noise block. It costs nothing if it "replaces".
- **Q3 · Does it work as a complete model? (deciding)** `ss10_cal` against `cp10_v4a`. **It has to "replace" in both blocks.**
  - **The stopping rule** is computed with the fixed calculation of experiment 28 on `ss10`: it does not set off below the score that excludes 0.7 % of its feasible episodes; it abandons below the minimum score that excludes 1.4 % of its completed episodes.
  - **One change, decided before seeing anything:** the calculation is done with `mj1`, `mj2` and `mj1s` together (until now, only `mj1` and `mj2`), because this model has to work in all three.
- **Candidate:** if Q3 succeeds, `ss10_cal` is confirmed once on a new exam (`eval_set_v10`, seed 2037, 1 200 scenarios), on `mj1`, `mj2` and `mj1s`:
  - against `cp10_v4a`, with the same rule in both blocks (deciding);
  - against `round8` (reported).
- **Also given, as description:**
  - `ss10` against `cp10` (without rule) in both blocks;
  - firm terrain (`mj0`) and double noise (`mj1s2`, at the edge of what was trained), with `cp10`, `cp10_v4a`, `lat5f_pi`, `lat7m_pi` and `mm10` alongside;
  - the minimum score with and without noise, which is what sank the stopping rule;
  - updates and steps of each training run, time per decision and breakdown by scenario type.
- **If Q3 does not succeed,** the block in which it fails is reported and the conclusion is that this recipe is not enough. **There are no further batches.**
- **Adoption:** even if it is confirmed, `round8` remains the adopted model while none of this is measured outside MuJoCo.

## Caveats (written before launching)

- **The noise is white:** each measurement errs independently. The error of a real GNSS lasts seconds (drift, jumps, delay). That exists in our own simulator (`gps` conditions), not here, and is outside this experiment.
- **It is only examined within what was trained:** levels 0, 1 and 2, and it is trained between 0 and 2. Nothing is said about more noise.
- **The comparison with the filter is uneven in one respect:** the filter is told how much noise there is and the memory is not. It goes against the memory.
- **The demonstration policies** with which training starts were not trained with noise. They are the same as in experiment 29.
- **The training curve is not compared with that of experiment 29:** here the control episodes carry noise.
- **The budget is the same time** (5.3 hours); updates and steps are given.
- **Only MuJoCo** and a single family of terrains, as since experiment 21.
- **The vineyard's 3 numbers and the position relative to the destination** still come from the map and the localisation.
- **Cost:** 3 training runs of 5.3 hours with 32 cores and their exams.

## Status (9 Dec 2026): finished and confirmed on `eval_set_v10` (result at the end)

- Code, configuration, tasks and tests written. The new simulator test passes on the laptop (`tests/test_robustness.py`).
- **Functional test, `12450442`: everything works** (16 minutes).
  - the 14 checks of `tests/test_latent.py` and the 2 for sensor noise pass on CESGA;
  - the 12-minute training run and the three small exams (a single model with noise and with double noise, and two together) finish correctly;
  - in 10 minutes it does 8 270 updates and collects 271 694 steps; memory used, 5.8 GB;
  - with 12 minutes of training it completes 2–8 % of the manoeuvres with noise: it only serves to see that everything runs.
- **Verified that the noise reaches the training data.** The lateral jitter the memory sees in each tenth of a second is, per episode, 0 to 6 cm (median 2.9 cm) in this experiment, both in the test and in the training runs already under way. In a training run without noise (experiment 30) it is 0.02 cm. It matches a level drawn between 0 and 2.
- **Launched on 8 Dec** (requested with "Yes, after the test"): training runs `12450513_[0-2]`, chained to the test (they started at 20:40), and exams `12450514_[0-6]`, chained to the training runs.
- **Cut off on 9 Dec at 00:39 and resumed.** The CESGA account hit its file-count quota (300 000) and all three training runs died at once, after 3.84 of 5.3 hours (the exams were cancelled automatically). It is not a model failure.
  - Last checkpoint saved: 00:25, at 3.75 hours, with 216 252 / 191 570 / 225 248 updates and 4.3–4.4 million steps.
  - To free files, the episodes of the already finished training runs (experiments 21 to 30) were packed into one `data.tar` per training run (`cluster/pack_data.sh`, job `12452701`); no information was deleted.
  - Resumed from that point for the 1.55 hours remaining (`cluster/tasks/lat31_resume.txt`, with `--demo 0` so as not to repeat the initial demonstrations): training runs `12452704_[0-2]` and exams `12452705_[0-6]`.
  - **Added caveat:** these training runs have a break in the middle. The 14 minutes of learning between the checkpoint and the cut are repeated, the drivers start again and the step count leaves out those collected in those 14 minutes (around 5 %). The total learning time is still 5.3 hours. The models of experiment 29 it is compared with had no break.
- **The new code is in a separate copy on CESGA** (`$STORE/HeadlandRL/tmp31`), so as not to change the files used by experiments 29 and 30. When they finish, the main folder is synchronised and the copies deleted.
- **Finished on 9 Dec at 02:31** (the three training runs, 5.27 hours of learning each) and examined (`12452705_[0-6]`). The ensemble with rule, `12453332`. Result below.

## Usage

```bash
# functional test (about 25 minutes)
sbatch --job-name=lat31p --time=01:00:00 --export=ALL,TASKS=cluster/tasks/lat31_test.txt cluster/task_batch.sbatch
# training runs and development exams, chained
J=$(sbatch --parsable --job-name=lat31 --array=0-2 --export=ALL,TASKS=cluster/tasks/lat31_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=lat31e --array=0-6 --export=ALL,TASKS=cluster/tasks/lat31_dev.txt cluster/task_batch.sbatch
```

The models are stored in `runs/latent31/seed_<n>/` and the exams in `runs/ensemble31/`. The stopping rule (`ss10_cal`) and the confirmation are launched afterwards, with the computed thresholds.

## Development result (9 Dec 2026)

**In one line:** trained with sensor noise, the memory no longer breaks down with noise and loses nothing without it. The three models together with the stopping rule (`ss10_cal`) replace the filter model of experiment 27 in both blocks: **candidate**, and later confirmed on the new exam (below). Weak point: in the infeasible manoeuvres it stops less and crashes more.

`dev_set_v2`, manoeuvres completed and, in brackets, crashes:

| Model | `mj0` | `mj1` | `mj2` | `mj1s` (with noise) | `mj1s2` (double noise) |
|---|---|---|---|---|---|
| `lat9s_pi` seed 0 | 90.9 (4.5) % | 90.9 (4.2) % | 86.6 (8.3) % | 91.1 (4.8) % | 91.8 (5.0) % |
| `lat9s_pi` seed 1 | 91.1 (9.8) % | 91.4 (9.5) % | 89.0 (13.7) % | 92.0 (9.5) % | 92.4 (9.0) % |
| **`lat9s_pi` seed 2 (median)** | 91.8 (5.5) % | 92.7 (4.7) % | 85.1 (9.8) % | **92.9 (6.3) %** | 93.9 (5.7) % |
| `lat7m_pi` seed 0 (memory without noise, exp. 29) | 90.5 (8.8) % | 91.1 (8.0) % | 87.2 (10.2) % | 83.1 (17.0) % | 60.0 (26.5) % |
| `lat5f_pi` seed 1 (filter) | 88.1 (9.0) % | 88.3 (9.3) % | 84.5 (12.3) % | 92.6 (8.7) % | 92.0 (9.3) % |
| `ss10` (the 3, no rule) | 94.6 (5.2) % | 94.8 (5.5) % | 90.9 (9.2) % | 94.4 (5.3) % | 94.2 (6.2) % |
| `mm10` (exp. 29, no rule) | 93.1 (7.5) % | 94.4 (6.3) % | 90.7 (8.8) % | 82.1 (18.7) % | 64.6 (30.8) % |
| `cp10` (filter, no rule) | 94.6 (5.2) % | 95.9 (5.8) % | 90.3 (12.0) % | 95.2 (5.5) % | 91.6 (10.2) % |
| **`ss10_cal`** (the 3, with rule) | 93.5 (4.2) % | 93.1 (4.5) % | 89.0 (7.7) % | **92.9 (4.5) %** | 92.6 (5.5) % |
| `cp10_v4a` (filter, with rule; exp. 27) | 93.5 (3.7) % | 94.2 (3.2) % | 89.4 (9.0) % | 93.3 (3.0) % | 89.2 (6.5) % |
| `round8` | 89.9 (4.2) % | 88.8 (5.2) % | 73.6 (12.0) % | 92.7 (2.0) % | not measured |

Training runs: 295 000 / 280 000 / 314 000 updates and 5.9 / 6.1 / 6.0 million steps counted (the count lacks those of the 14 minutes repeated because of the cut).

- **Median seed: seed 2** (1 442 / 1 463 / 1 454 manoeuvres completed summing `mj1`, `mj2` and `mj1s`).
- **Q1 · Does the memory cope with the noise?**
  - **Against the memory of experiment 29, with noise: beats.** 92.9 % against 83.1 % (+9.9 points; 67 scenarios for and 14 against, p < 0.0001) and it crashes much less (6.3 % against 17.0 %; 21 / 85, p < 0.0001).
  - **Against itself, with noise against without noise: by the letter of the rule, it does not cope.** It completes the same (92.9 % against 92.7 %; 8 / 7, p = 1), but it crashes more with noise (6.3 % against 4.7 %; 11 / 1, p = 0.006). That is 1.6 points of crashes, far from the 9 lost by the memory of 29, but the fixed rule counts any increase with p < 0.05.
  - With double noise, the edge of what was trained, it stays the same (93.9 % and 5.7 % crashes).
- **Q2 · Does it cost anything without noise? No.** Against `lat7m_pi` seed 0 on `mj1` and `mj2`: 88.9 % against 89.1 % (58 / 60, p = 0.93) and it does not crash more (7.2 % against 9.1 %; 55 / 77, p = 0.07).
- **The three together without rule (description):** `ss10` replaces `cp10` in both blocks. Without noise, 92.8 % against 93.1 % (30 / 33, p = 0.80) and fewer crashes (7.3 % against 8.9 %; 31 / 50, p = 0.04). With noise, 94.4 % against 95.2 % (11 / 15, p = 0.56) and the same crashes (5.3 % and 5.5 %).
- **The score with which the model sees itself no longer sinks with noise.** In the manoeuvres `ss10` completes, the minimum score has a median of 12.2 (`mj1`), 11.7 (`mj2`) and 12.1 (`mj1s`). In `mm10` it was 26.9 without noise and −0.4 with noise.
- **Thresholds of the stopping rule** (fixed calculation, with `mj1`, `mj2` and `mj1s` together): does not set off below −6.54 and abandons below −26.62. With the old calculation (only `mj1` and `mj2`) they would have been −7.97 and −27.36.
- **Q3 · Does it work as a complete model? (deciding) Yes: `ss10_cal` replaces `cp10_v4a` in both blocks.**
  - **Without noise:** 91.1 % against 91.8 % (−0.7 points; 38 / 46, p = 0.45) and the same crashes (6.1 % both; 45 / 45).
  - **With noise:** 92.9 % against 93.3 % (−0.4 points; 17 / 19, p = 0.87); it crashes in 4.5 % against 3.0 % (21 / 12, p = 0.16).
- **Against `round8`** (reported): without noise it completes 9.9 points more (129 / 23, p < 0.0001) and crashes less (6.1 % against 8.6 %; p = 0.02). With noise it completes the same (92.9 % against 92.7 %; 17 / 16) and **crashes more** (4.5 % against 2.0 %; 23 / 8, p = 0.01).
- **With double noise** (description): `ss10_cal` completes more than `cp10_v4a` (92.6 % against 89.2 %; 35 / 17, p = 0.02) with similar crashes (5.5 % and 6.5 %).
- **Time per decision:** median 22 ms.

### The weak point: it stops less in the infeasible manoeuvres

| | Does not set off (feasible / infeasible) | Abandons (feasible / infeasible) | Crashes (feasible / infeasible) |
|---|---|---|---|
| `ss10_cal`, no noise | 0.7 / 12.7 % | 2.1 / 4.0 % | 3.1 / **31.7 %** |
| `cp10_v4a`, no noise | 0.7 / 22.2 % | 2.7 / 13.5 % | 4.2 / 22.2 % |
| `ss10_cal`, with noise | 0.7 / 14.3 % | 1.3 / 0.0 % | 1.9 / **27.0 %** |
| `cp10_v4a`, with noise | 0.9 / 22.2 % | 2.8 / 19.0 % | 2.4 / 7.9 % |

- **In the feasible manoeuvres it crashes as much as or less than `cp10_v4a`; in the infeasible ones, more:** without noise 31.7 % against 22.2 % (25 / 13, p = 0.07) and with noise 27.0 % against 7.9 % (14 / 2, p = 0.004).
- **The fixed rule does not capture this,** because it counts the crashes of all episodes together and the infeasible ones are 63 of 600. The verdict must be read with this in view.
- **Probable explanation:** the thresholds come out very low (it abandons below −26.6; that of experiment 29 was −4.6), so the rule hardly ever abandons. The fixed calculation looks at the worst 1.4 % of completed manoeuvres, and these models complete some with very low scores.
- **By scenario type** (`ss10_cal` without noise / with noise; in square brackets `cp10_v4a`):
  - in distribution: 90.4 (3.8) / 93.3 (1.7) % [91.2 (3.8) / 92.5 (2.5) %];
  - new geometry: 97.5 (1.7) / 98.3 (0.8) % [99.2 (1.7) / 99.2 (0.8) %];
  - new vehicle: 84.8 (7.9) / 84.8 (6.7) % [85.3 (7.1) / 86.6 (4.2) %];
  - both: 91.5 (0.8) / 94.1 (0.8) % [92.8 (6.2) / 94.1 (5.0) %];
  - at the limit of feasibility: 86.5 (19.5) / 91.7 (15.0) % [84.4 (14.0) / 91.7 (3.0) %].
- **Candidate: `ss10_cal`.** It is confirmed once on `eval_set_v10` (seed 2037), as fixed: exam `12453343` and five jobs `12453344_[0-4]` (`ss10_cal` and `cp10_v4a` on `mj1`, `mj2` and `mj1s`; `round8` on the three separately). Tasks in `cluster/tasks/lat31_v10.txt` and `lat31_conf.txt`.

## Confirmation on `eval_set_v10` (9 Dec 2026)

**In one line:** confirmed. The three models with memory trained with noise and stopping rule (`ss10_cal`) replace the filter model of experiment 27 without noise and with noise; on this exam, they also complete more. The weak point also repeats: in the infeasible manoeuvres they crash more.

The exam (`12453343`) and the five jobs (`12453344_[0-4]`) finished correctly. `eval_set_v10` (seed 2037; 1 200 scenarios, 1 058 feasible). Manoeuvres completed and, in brackets, crashes:

| Model | No noise (`mj1` and `mj2`) | With noise (`mj1s`) | `mj1` | `mj2` |
|---|---|---|---|---|
| **`ss10_cal`** (memory with noise) | **92.1 % (5.8 %)** | **95.0 % (3.2 %)** | 95.6 (3.7) % | 88.7 (8.0) % |
| `cp10_v4a` (filter, experiment 27) | 89.5 % (7.2 %) | 92.6 % (4.1 %) | 92.5 (4.4) % | 86.4 (10.0) % |
| `round8` | 83.1 % (8.3 %) | 92.0 % (2.8 %) | 90.5 (4.4) % | 75.6 (12.2) % |

- **Against `cp10_v4a` (deciding): replaces in both blocks.**
  - **Without noise:** +2.6 points (116 scenarios for and 60 against, p < 0.0001) and fewer crashes (5.8 % against 7.2 %; 76 / 109, p = 0.02).
  - **With noise:** +2.4 points (47 / 22, p = 0.004) and it does not crash more (3.2 % against 4.1 %; 30 / 40, p = 0.28).
  - With the usual criterion, it **beats** in both blocks. In development it tied (−0.7 and −0.4 points), so the advantage must be taken with care: what was fixed, and holds, is that it replaces.
- **Against `round8` (reported):**
  - without noise it completes 9.0 points more (235 / 44, p < 0.0001) and crashes less (5.8 % against 8.3 %; 103 / 163, p = 0.0003);
  - with noise it completes 3.0 points more (51 / 19, p = 0.0002) and crashes the same (3.2 % against 2.8 %; 36 / 31, p = 0.63). In development it crashed more than `round8` with noise; here it does not.
- **The weak point is confirmed: the infeasible manoeuvres.**

  | | Does not set off (feasible / infeasible) | Abandons (feasible / infeasible) | Crashes (feasible / infeasible) |
  |---|---|---|---|
  | `ss10_cal`, no noise | 0.9 / 7.7 % | 1.1 / 4.9 % | 2.9 / **27.5 %** |
  | `cp10_v4a`, no noise | 1.5 / 22.5 % | 2.0 / 14.8 % | 5.7 / 18.3 % |
  | `round8`, no noise | | | 8.0 / 10.6 % |
  | `ss10_cal`, with noise | 1.0 / 9.2 % | 0.4 / 3.5 % | 1.1 / **19.0 %** |
  | `cp10_v4a`, with noise | 1.6 / 23.2 % | 2.3 / 24.6 % | 3.6 / 7.7 % |
  | `round8`, with noise | | | 2.5 / 5.6 % |

  - In the feasible manoeuvres it crashes less than the other two (against `cp10_v4a`: 27 / 86 without noise and 6 / 32 with noise, p < 0.0001).
  - In the infeasible ones it crashes more than `cp10_v4a` (49 / 23, p = 0.003 without noise; 24 / 8, p = 0.007 with noise) and more than `round8` (71 / 23 and 27 / 8, p < 0.002).
  - The stopping rule hardly acts: it leaves 8–9 % of the infeasible ones without setting off (that of `cp10_v4a`, 23 %) and abandons 4–5 % (15–25 %).
- **By scenario type** (without noise / with noise; `ss10_cal` and, in square brackets, `cp10_v4a`):
  - in distribution: 92.5 (4.2) / 94.3 (2.1) % [90.6 (4.4) / 94.3 (0.4) %];
  - new geometry: 95.8 (0.4) / 97.5 (0.4) % [95.8 (1.5) / 95.8 (1.7) %];
  - new vehicle: 88.6 (5.4) / 91.3 (2.9) % [83.4 (12.1) / 85.2 (10.4) %];
  - both: 93.7 (2.1) / 96.2 (1.7) % [90.6 (4.8) / 94.1 (3.8) %];
  - at the limit of feasibility: 84.9 (19.8) / 94.0 (11.0) % [80.7 (14.8) / 91.6 (5.0) %].
- **Time per decision:** median 22 ms.
- **`eval_set_v10` is now used.** Nothing has been touched after seeing it. The next unused exam would be `eval_set_v11` (seed 2038).

**Conclusion.** The world model with memory no longer needs the particle filter or the bicycle equations, not even with sensor noise: it was enough to train it with noise, without adding any hand-written filtering and without telling it how much noise there is. It is the best model measured so far in MuJoCo in completed manoeuvres. **But the adopted model does not change**, for three reasons:

- **The infeasible manoeuvres.** When the manoeuvre cannot be done, this model attempts it and crashes in 19–28 % of cases; `round8`, in 6–11 %. The stopping rule, computed with the fixed calculation, hardly holds it back. This must be solved before considering adopting it (another way of fixing the thresholds, or what experiment 28 taught about recognising infeasible manoeuvres), in another experiment and with another exam.
- **The noise is white.** The error of a real GNSS lasts seconds; that is not measured here.
- **Only MuJoCo,** as since experiment 21.

Caveat that still stands: these three training runs had a break in the middle (file quota) and were resumed.
