# Experiment 32 · Training the world model without the Hybrid A* guide path

**Question:** the world model is trained leaning on a classical planner (Hybrid A*): each training scenario carries its guide path. If that support is removed and it is only rewarded for reaching the goal, does it learn to drive equally well?

**Background.** Route 3 of the analysis of 7 December 2026 (what is still hand-written in the world model), requested on 8 December with "Meanwhile, prepare route 3". It is the riskiest route: the first world model (experiment 4) did not learn without a guide, although back then it did not have a learned value either.

## Where Hybrid A* enters training today

| Piece | What it does today | What replaces it |
|---|---|---|
| **The reward** | 3 points for each metre advanced along the guide path | 3 points for each metre closer to the goal in a straight line |
| **The mid-manoeuvre starts** | half of the episodes start at a random point on the guide path, to see early on how a manoeuvre ends | that half starts where the vehicle ends up after driving it at random from the goal |
| **The demonstrations** | 3 of the 24 drivers start with 60 000 steps of PPO policies, which were trained with the guide path | nothing: all drivers explore from the start |
| **The scenario list** | only scenarios in which Hybrid A* found a manoeuvre | **not changed** (see caveats) |

The rest of the reward does not come from the planner and is not touched: 100 points for arriving, 10 for entering the goal area, −10 for crashing, −0.1 per step and −2 per gear change.

- **The new reward does not say which way to go.** What it adds up along a manoeuvre depends only on where it starts and where it ends, not on the route. It gives hints for exploring, but for now it penalises the segments in which one has to move away from the goal.
- **The new starts** (`start_from_goal` in `experiments/21_latent/train_latent.py`): the vehicle is placed at the goal and driven at random in the same simulator, for 1 to 5 segments of 3 to 12 seconds. The first segment is in reverse, because the goal is reached driving forwards. If a command ends in a crash, it is undone and another steering value is drawn. It uses neither a planner nor vehicle equations.

## What is known before starting

- **The reference already exists:** `lat4_pi` (experiment 23), trained with all three pieces. On `dev_set_v2`, `mj1` and `mj2` pooled: 89.1 / 86.1 / 89.1 % of manoeuvres completed in its 3 seeds (crashes in 6.2 / 8.2 / 10.3 %).
- **The new starts mostly cover the end of the manoeuvre.** Measured on 8 Dec on the laptop, with the simple physics and the `joint_v1` library (200 starts of each type; `starts.py`):

  | Starts | Distance to the goal (p10 / median / p90) | Heading error relative to the goal | Inside a row |
  |---|---|---|---|
  | guide path | 1.4 / 4.3 / 8.2 m | 22 / 90 / 168° | 2 % |
  | from the goal | 1.0 / 2.8 / 5.9 m | 3 / 13 / 41° | 14 % |

  5 % of the attempts do not move away from the goal and that episode starts from the real start. The beginning of the manoeuvre has to be covered by the model exploring from the real start.
- **How much the demonstrations weigh has never been measured.**

## What is built (fixed on 8 Dec 2026, before launching)

The same as `lat4_pi` (small model, second batch, library `joint_c6_v1`, true vehicle, 3 seeds, 5.3 hours, final model), removing the pieces one after another:

| Variant | Reward | Mid-manoeuvre starts | Demonstrations |
|---|---|---|---|
| `lat4_pi` (reference, already trained) | guide path | guide path | yes |
| `reward` | **getting closer to the goal** | guide path | yes |
| `starts` | getting closer to the goal | **from the goal** | yes |
| `nothing` | getting closer to the goal | from the goal | **no** |

`nothing` does not use Hybrid A* to learn, except in the scenario list. The two intermediate steps serve to find out which piece is costly, if any.

- **In the code:** `configs/train_lat_mj_c6e.yaml` (the reward), `train_latent.py --starts meta` and `--demo 0`. Without those options everything behaves as before.
- **Nothing changes when examining:** the exam uses neither the reward nor the mid-manoeuvre starts.

## Rules (fixed on 8 Dec 2026, before launching)

- **How it is measured:** as in experiments 23–30. `dev_set_v2`, policy alone (`plan=0`), `mj1` and `mj2` pooled (1 074 feasible manoeuvres), scenario by scenario (exact McNemar).
- **Which model represents each variant:** its median seed by completed manoeuvres. All three are given. The reference is `lat4_pi` seed 0, as in experiments 29 and 30.
- **Q1 · Can it be trained without the guide path? (deciding)** `nothing` against `lat4_pi`. **Yes** if it "replaces": does not complete fewer with p < 0.05, is not more than 2 points below and does not crash more with p < 0.05.
- **Q2 · Which piece is costly?** Each step against the previous one (`reward` against `lat4_pi`, `starts` against `reward`, `nothing` against `starts`), with the usual criterion:
  - **beats:** at least 1.5 points more with p < 0.05 and without crashing more with p < 0.05;
  - **falls short:** completes fewer with p < 0.05;
  - **ties:** otherwise.
- **Also given, as description:**
  - what the manoeuvres completed by each variant look like: segments, time and distance to the rows (the guide path favoured manoeuvres with few segments);
  - crashes in the feasible and in the infeasible manoeuvres;
  - `mj0` and `mj1s`, the breakdown by scenario type and the training curves with their updates and steps.
- **What is decided:**
  - if Q1 succeeds, the following world models are trained without a guide path, and the next step is to also remove the filter on the scenario list;
  - if it does not succeed, Q2 says which piece must be kept or replaced better. **There are no further batches in this experiment.**
- **No model is adopted:** the three variants receive the true vehicle, which is not available on a real vehicle. That is why there is no confirmation exam and `eval_set_v10` is not touched.
- **Prediction, written beforehand:** it is the riskiest route. Most likely `reward` loses little and the drop, if any, comes from the starts, because the new ones cover less.

## Caveats (written before launching)

- **The scenario list is still filtered by Hybrid A*:** it only trains with vineyards and vehicles for which the planner found a manoeuvre, and the start pose is that of the library. Removing that filter mixes this question with that of experiment 28 (training while seeing infeasible manoeuvres) and is left for later.
- **The exam also uses Hybrid A*** to say which manoeuvres are feasible. That is measuring, not training.
- **The new reward is still hand-written,** but it only says where the goal is, which is the definition of the task.
- **The starts from the goal have hand-chosen rules** (long segments, the first one in reverse). The first versions, with plain random commands, did not get even 1.5 m away from the goal. They use neither the vineyard nor the vehicle.
- **Driving from the goal costs simulator time:** the `starts` and `nothing` variants will collect fewer steps in the same 5.3 hours. Updates and steps are given.
- **The reference was trained on 1 December** with the same recipe; the training code has changed since then only in options that are switched off here (memory, map).
- **The ladder does not fully separate the pieces:** each step is measured with the previous ones already removed.
- **Only MuJoCo** and a single family of terrains, as since experiment 21.
- **Cost:** 9 training runs of 5.3 hours with 32 cores and their exams.

## Status (9 Dec 2026): finished (result at the end)

- Code, configuration, tasks and tests written. The 2 new tests (`tests/test_no_guide_path.py`: the reward does not look at the guide path; the starts from the goal do not begin in collision) pass on the laptop.
- **Functional test, `12450951`: it ran completely** (41 minutes, 5.6 GB; the limit was 1 hour).
  - All 16 tests pass (14 for the latent model and the 2 new ones). They take 22 minutes on a CESGA node: for another functional test, request more than 1 hour.
  - Starts in MuJoCo with the training library (300 per type; p10 / median / p90). Guide path: 1.3 / 5.2 / 11.4 m from the goal, heading error 18 / 91 / 159°, 2 % inside a row. From the goal: 1.0 / 2.7 / 5.1 m, 2 / 12 / 38°, 20 % inside a row; 10 of 300 attempts do not move away from the goal; 0.54 s per attempt. It matches the laptop measurement: the starts from the goal end up closer and better oriented than those of the guide path.
  - Short training runs: `nothing` 15 761 updates and 211 257 steps in 12 minutes; `reward` 6 683 and 125 701 in 4 minutes. 54 % of the episodes of `nothing` start from the real start, as expected (half, plus the failed attempts from the goal).
  - The small exam of the 12-minute `nothing` model works from start to finish (it completes between 18 and 38 % depending on the regime; it is only a check that everything fits together).
- **Launched on 8 Dec** (requested with "Yes, after the test"): training runs `12451078_[0-8]`, running since 22:02 (they finish around 3:20 on 9 Dec), and exams `12451079_[0-8]`, chained to the training runs. Verified at start-up that each variant uses its own setting: `reward` starts from the guide path and 3 demonstration drivers; `starts` starts from the goal and 3 demonstration drivers; `nothing` starts from the goal and none.
- **Cut off on 9 Dec at 00:39 and resumed.** The CESGA account hit its file-count quota (300 000) and the nine training runs died at once, after 2.6 of 5.3 hours (the exams were cancelled automatically). It is not a model failure.
  - Last checkpoint saved: 00:32, at 2.50 hours, with 254 000–268 000 updates and 2.6–3.1 million steps.
  - To free files, the episodes of the already finished training runs (experiments 21 to 30) were packed into one `data.tar` per training run (`cluster/pack_data.sh`, job `12452701`); no information was deleted.
  - Resumed from that point for the 2.80 hours remaining (`cluster/tasks/lat32_resume.txt`, with `--demo 0` in all of them: the initial demonstrations had already been given and are not repeated): training runs `12452706_[0-8]` and exams `12452707_[0-8]`.
  - **Added caveat:** the nine training runs have the same break in the middle. The 7 minutes of learning between the checkpoint and the cut are repeated, the drivers start again and the step count leaves out those collected in those 7 minutes (around 2 %). The total learning time is still 5.3 hours. The reference `lat4_pi` had no break; among the three steps the comparison remains even.
- **Finished on 9 Dec at 03:46** (the nine training runs, 5.18 hours of learning each) and examined (`12452707_[0-8]`). Result below.
- **The new code is in a separate copy on CESGA** (`$STORE/HeadlandRL/tmp32`), so as not to change the files used by experiment 31. When both finish, the main folder is synchronised and the copies deleted.

## Usage

```bash
# where the episodes start, with and without guide path (description only)
uv run python experiments/32_latent_no_guide/starts.py --n 300
# functional test (about 45 minutes)
sbatch --job-name=lat32p --time=01:00:00 --export=ALL,TASKS=cluster/tasks/lat32_test.txt cluster/task_batch.sbatch
# training runs and exams, chained
J=$(sbatch --parsable --job-name=lat32 --array=0-8 --export=ALL,TASKS=cluster/tasks/lat32_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=lat32e --array=0-8 --export=ALL,TASKS=cluster/tasks/lat32_dev.txt cluster/task_batch.sbatch
```

The models are stored in `runs/latent32/<variant>/seed_<n>/` (exams: `lat10p_pi`, `lat10s_pi` and `lat10n_pi` in `runs/ensemble32/`).

## Result (9 Dec 2026)

**In one line:** no. Without the guide path the model learns to drive, but worse and less reliably: the model with nothing from the planner completes 7 points fewer than the reference. The most costly piece is the reward, not the starts (the opposite of the prediction).

`dev_set_v2`, policy alone, manoeuvres completed and, in brackets, crashes:

| Variant | `mj1` and `mj2` pooled, seeds 0 / 1 / 2 | The 3 seeds pooled | Updates (thousands) | Steps (millions) |
|---|---|---|---|---|
| `lat4_pi` (reference, with guide path) | **89.1** / 86.1 / 89.1 % (6.2 / 8.2 / 10.3 %) | 88.1 % (8.3 %) | 532 / 542 / 557 | 5.9 / 6.0 / 6.2 |
| `reward` (`lat10p_pi`) | 70.2 / 86.5 / **75.0** % (8.9 / 11.8 / 15.6 %) | 77.2 % (12.1 %) | 468 / 540 / 542 | 5.8 / 6.1 / 6.1 |
| `starts` (`lat10s_pi`) | 87.6 / **86.9** / 77.2 % (7.8 / 8.8 / 19.3 %) | 83.9 % (12.0 %) | 534 / 548 / 525 | 5.5 / 5.5 / 5.4 |
| `nothing` (`lat10n_pi`) | 88.2 / 80.3 / **81.8** % (10.6 / 13.5 / 4.5 %) | 83.4 % (9.5 %) | 535 / 536 / 524 | 5.4 / 5.3 / 5.3 |
| `round8` | 81.2 % (8.6 %) | | | |

In bold, the median seed of each variant, which is the one entering the rules.

- **Q1 · Can it be trained without the guide path? (deciding) No.** `nothing` against `lat4_pi`: 81.8 % against 89.1 % (−7.4 points; 53 scenarios for and 132 against, p < 0.0001). It crashes less (4.5 % against 6.2 %; 30 / 51, p = 0.03), but because it fails to finish: of its 196 uncompleted feasible manoeuvres, 161 are due to running out of time.
- **Q2 · Which piece is costly?**
  - **`reward` against `lat4_pi`: falls short.** 75.0 % against 89.1 % (−14.2 points; 34 / 186, p < 0.0001) and it crashes more than twice as much (15.6 % against 6.2 %; 144 / 32, p < 0.0001).
  - **`starts` against `reward`: beats.** 86.9 % against 75.0 % (+11.9 points; 161 / 33, p < 0.0001) and it crashes less (8.8 % against 15.6 %; 48 / 129, p < 0.0001).
  - **`nothing` against `starts`: falls short.** 81.8 % against 86.9 % (−5.1 points; 57 / 112, p < 0.0001), with fewer crashes (4.5 % against 8.8 %; 23 / 75, p < 0.0001).
- **No variant replaces the reference.** The closest is `starts`: 86.9 % against 89.1 % (−2.2 points; 44 / 68, p = 0.03) and more crashes (8.8 % against 6.2 %; 56 / 25, p = 0.0008).
- **What weighs most is the spread between seeds.** With the guide path the three seeds stay between 86 and 89 %. Without it, each variant has at least one bad seed (70, 77 and 80 %) and a good one (86–88 %, almost like the reference, although with more crashes). That is why the comparisons between steps depend heavily on which seed ends up as the median:
  - pooling the three seeds, `reward` loses 10.9 points against the reference, `starts` 4.2 and `nothing` 4.7 (all with p < 0.0001);
  - seen that way, `starts` and `nothing` are the same (83.9 % and 83.4 %; 265 / 249, p = 0.51): **it cannot be said that removing the demonstrations is costly**, even though the fixed rule, with the medians, says it falls short;
  - that the starts from the goal improve on the `reward` step is visible both ways (+11.9 points with the medians, +6.7 pooling seeds).
- **The control during training did not warn of this.** In the last checks, on the training scenarios, the nine repetitions completed 84–91 % (the reference, 90–93 %). The bad seeds only show up in the exam.
- **Where the bad seeds fail:** in the narrowest scenarios, and almost always by going round in circles until running out of time. `nothing` seed 2 completes 42.5 % of the nominal scenarios (the reference, 100 %) and 49.0 % of those at the limit; in the other types it stays close to the reference. `reward` seed 0 does the same (40.0 % and 42.7 %).
- **By scenario type** (medians: `lat4_pi` / `reward` / `starts` / `nothing`):
  - nominal: 100.0 (0.0) / 82.5 (17.5) / 95.0 (0.0) / 42.5 (0.0) %;
  - in distribution: 89.6 (5.8) / 65.8 (22.9) / 90.0 (5.8) / 81.2 (5.0) %;
  - new geometry: 97.9 (0.8) / 90.8 (5.0) / 98.3 (1.2) / 95.4 (0.8) %;
  - new vehicle: 75.9 (13.3) / 67.0 (20.8) / 73.2 (17.9) / 79.5 (8.3) %;
  - both: 92.4 (2.1) / 78.8 (12.5) / 86.0 (10.0) / 90.7 (3.3) %;
  - at the limit of feasibility: 84.4 (11.0) / 64.6 (16.5) / 81.2 (11.0) / 49.0 (6.0) %.
- **What the manoeuvres look like** (the 674 episodes completed by all four medians): `lat4_pi` 2.09 segments and 21.6 s; `reward` 1.88 and 21.3 s; `starts` 1.96 and 21.5 s; `nothing` 2.28 and 23.0 s. The minimum distance to the rows, 0.26–0.31 m in all. Without a guide path no manoeuvres of a different style appear; `nothing` uses somewhat more segments and time.
- **Crashes in feasible / infeasible** (medians): `lat4_pi` 5.1 / 15.9 %; `reward` 15.6 / 15.1 %; `starts` 8.2 / 14.3 %; `nothing` 3.3 / 15.1 %.
- **Firm terrain and sensor noise** (`mj0` and `mj1s`, medians against `lat4_pi`): the same as above. `reward` −11.5 and −9.9 points; `starts` −2.0 and −2.0 (no significant difference in completed, but it crashes more); `nothing` −7.6 and −6.1.
- **Steps collected:** `starts` and `nothing` collect 10 % fewer than the reference in the same time, as expected (driving from the goal costs simulator time). The updates are the same, except `reward` seed 0 (468 000, 13 % fewer; it is also its worst seed).

**The prediction got the piece wrong.** `reward` was expected to lose little and the drop to come from the starts. It was the other way round: removing the guide-path reward is what costs most, and the starts from the goal, which cover less, recover a good part. Probable explanation, unverified: the reward for getting closer in a straight line punishes the segments in which one has to move away from the goal, and seeing many easy manoeuvre endings (the starts from the goal end up close and well oriented) partly compensates for it.

**What is decided** (as fixed):
- **The following world models are still trained with the guide path.** The filter on the scenario list is not removed.
- **The piece that would need a better replacement is the reward.** The starts from the goal and training without demonstrations are not ruled out, but they have not been tested separately (the ladder measures them with the reward already changed).
- **There are no further batches in this experiment** and no model is adopted. `eval_set_v10` has not been touched here.

Caveats that still stand: a single median seed per variant with a lot of spread; the nine training runs had the same break in the middle and the reference did not; only MuJoCo.
