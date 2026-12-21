# Experiment 38 · A strong baseline (MPPI) and the planner without its correction

**Status (17 Dec 2026):** programmed and tested on the laptop. CESGA test and development tuning finished on the night of the 16th. Variant `mppi_b` (`H=50`) chosen. Exam finished on 17 Dec (job 12673369): 14 of the 15 planned comparisons hold. Experiment closed.

**Purpose.** The paper's only external method is Hybrid A* with a tracker that plans once, does not identify the vehicle and cannot stop. It is an easy comparison to win, and a reviewer will ask for a current predictive controller. In addition, the planner (`round8`) runs in MuJoCo with a component that hurts it there, the kinematic correction: in development it completes 81.2 % with it and 87.0 % without it.

**Background.** Requested on 16 Dec 2026 with "Yes, prepare it", in answer to "Shall I prepare the MPPI baseline to launch it on CESGA?". Nothing is trained.

## What is examined

**`mppi`** (`mppi.py`): sampling-based predictive control (MPPI, Williams et al. 2017) on a Hybrid A* path. Nothing learned. It is given everything the planner has that is compatible with classical control:

| Component | What it uses |
|---|---|
| Vehicle | the particle filter of `round8`, with the same declared sensor noise |
| Internal model | the same kinematic simulator, with the unmodelled dynamics identified by the filter |
| Path | Hybrid A* with the identified vehicle, up to 5 segments, with the largest possible clearance of 0.20, 0.10 and 0 m |
| Command | at each step, weighted mean of many command sequences simulated for a few seconds. Half are drawn around the previous solution and the other half around what the classical tracker would do (idea from Biased-MPPI, Trevisan and Alonso-Mora 2024), which is what teaches it to change gear |
| Safety | the mean is driven, unless with any of 5 vehicles from the filter it crashes, or comes out worse than the best sample, the tracker or braking by more than 0.2 m of path |
| Getting stuck | if it goes 3 s without advancing along the path, it brakes and replans from where it is. It also replans while moving if the filter sees that the vehicle turns 5 % less than it believed when planning. Up to 6 times, as in experiment 14 |

**`round8_nocorr`** (`oct0=` in `exam.sh`): the planner without the kinematic correction. Everything else the same.

## Rules (fixed on 16 Dec 2026, before measuring anything)

1. **MPPI tuning only on `dev_set_v2`**, with the variants in the table below, in `base` and `mj1`. The one with the highest percentage of feasible manoeuvres completed, adding up both conditions, is chosen. If two are within 1 point, the one that crashes less.
2. **Exam:** `eval_set_v12`, the 11 conditions of experiment 36, once only and with the chosen variant. `round8_nocorr`, in the same 11.
3. **Mandatory caveat in the paper:** `eval_set_v12` was already used on 10 December. These two systems are added **after** seeing that result. Neither MPPI nor its parameters are chosen by looking at that exam, but the comparison was not planned at the time.
4. **The usual criteria** (README of 36): beats, replaces, falls short.
5. **Predictions:**

   | | Comparison | Blocks | Prediction |
   |---|---|---|---|
   | B1 | `ss10_r` against `mppi` | all eight | beats in all |
   | B2 | `round8` against `mppi` | our own simulator | beats |
   | B3 | `ss10_r` against `round8_nocorr` | field without noise | beats |
   | B4 | `ss10_r` against `round8_nocorr` | the four unseen physics | beats |

6. **If MPPI wins in any block, it is published anyway.**

## MPPI variants compared in development

| Name | Samples | Horizon | Temperature | Noise |
|---|---|---|---|---|
| `mppi_a` | 256 | 3 s | 0.1 | 0.3 |
| `mppi_b` | 256 | 5 s | 0.1 | 0.3 |
| `mppi_c` | 256 | 3 s | 0.03 | 0.3 |
| `mppi_d` | 256 | 3 s | 0.1 | 0.5 |
| `mppi_e` | 1024 | 3 s | 0.1 | 0.3 |

## How it is launched (each step, with permission)

```
# 1. test on the node: unit tests and 32 development scenarios; gives the time per scenario
sbatch --job-name=mppi38p --time=02:00:00 --export=ALL,TASKS=cluster/tasks/mppi38_test.txt cluster/task_batch.sbatch
# 2. development (11 jobs) and choice of the variant
sbatch --job-name=mppi38d --array=0-10 --export=ALL,TASKS=cluster/tasks/mppi38_dev.txt cluster/task_batch.sbatch
uv run python experiments/38_mppi/analyse.py --choose
# 3. exam (22 jobs), with the options of the chosen variant in MPPI
sbatch --job-name=mppi38 --array=0-21 --export=ALL,TASKS=cluster/tasks/mppi38_v12.txt,MPPI=<options> cluster/task_batch.sbatch
uv run python experiments/38_mppi/analyse.py
```

## Before launching: tests on the laptop (16 Dec)

- **First version:** 12 scenarios from `dev_set_v2` (one in every 50), medium perturbations: 7 of 11 feasible, 0 crashes. Three programming defects, fixed: it almost always drove with the best sample instead of the mean, it did not replan on discovering that the vehicle turns less, and it took about 6 s to realise it was stuck.
- **Batched Hybrid A\*** (`astar_batched.py`): the same path, point by point, as the original (`tests/test_mppi.py`), about 8 times faster.
- **Fixed version** (`try_local.py`, `H=30`), the same 12 scenarios: 8 of 11 feasible, 0 crashes, driving with the mean in 94–99 % of steps. The three missing ones run out of time with 2–4 replans (manoeuvres with reversing and vehicles that turn little). In the infeasible one it stays stopped without crashing. In MuJoCo (field terrain), 5 of 5.
- **Time:** about 90 ms per 0.1 s decision and about 50 s per scenario on the laptop, Hybrid A\* included.
- These are very few scenarios: they show that it works, not how it compares with anything.

## Test on CESGA (16 Dec, job 12669961, 26 min)

32 development scenarios, 28 feasible. The four unit tests pass. No crashes with MPPI; all its failures are timeouts.

**Fixes tried and discarded, before seeing the full development run.** In six scenarios that MPPI does not finish, two kinds of jam were seen: it drifts off the path and advancing takes it further away, or it brakes before a crash and creeps forward by centimetres without the stuck detection triggering. On the laptop we tried planning with a 10 % larger radius, replanning on deviating 0.3 m, requiring 0.5 m of progress in 3 s and allowing 12 replans. Depending on the combination, 0 or 1 of the six are fixed, and not always the same one. None is adopted: `mppi.py` stays as launched.

## Development tuning (16 Dec, job 12670154)

`dev_set_v2`, 600 scenarios, 537 feasible. Feasible manoeuvres completed (% of scenarios with a crash):

| System | `base` | `mj1` | Both | ms per decision |
|---|---|---|---|---|
| `mppi_a` | 75.2 (0.5) | 75.2 (2.2) | 75.2 (1.3) | 56 |
| **`mppi_b`** | 79.9 (0.2) | 80.4 (1.3) | **80.2 (0.8)** | 85 |
| `mppi_c` | 79.1 (0.3) | 80.4 (2.2) | 79.8 (1.2) | 56 |
| `mppi_d` | 71.9 (0.2) | 75.0 (1.3) | 73.5 (0.8) | 55 |
| `mppi_e` | 75.8 (0.3) | 75.8 (2.3) | 75.8 (1.3) | 225 |
| `round8_nocorr` | 93.5 (0.5) | 90.9 (4.8) | 92.2 (2.7) | 260 |

**Chosen: `mppi_b`**, by rule 1: it completes the most and, against `mppi_c` (0.4 points behind), crashes the least. In the exam, `MPPI=H=50`.

In `mj1`, pairing the same scenarios with what was already measured:

| | Completes | Crashes |
|---|---|---|
| `ss10_r` | 93.3 | 3.0 |
| `round8_nocorr` | 90.9 | 4.8 |
| `round8` | 88.8 | 5.2 |
| `mppi_b` | 80.4 | 1.3 |

`ss10_r` against `round8_nocorr`: +2.4 points (p = 0.047); crashes, no clear difference (p = 0.10). Against `mppi_b`: +12.9 points (p < 10⁻¹³); crashes, p = 0.06 in favour of MPPI.

**Noted before the exam, without changing the predictions or the criteria:** MPPI crashes less than the others. "Beats" requires not crashing more, so B1 and B2 may come out "does not replace" even if the difference in manoeuvres is large. B3 is close to the limit.

## Exam (17 Dec, job 12673369)

22 tasks, all finished (12–15 min `round8_nocorr`, 29–36 min `mppi`), 1200 scenarios per condition. Full tables in `result.md` and `table.csv`. The other systems are those of experiment 36, not repeated.

Feasible manoeuvres completed (% of scenarios with a crash):

| Block | `mppi` | `round8` | `round8_nocorr` | `ss10_r` |
|---|---|---|---|---|
| in-house without noise | 75.1 (1.8) | 91.5 (1.2) | 90.4 (2.0) | 91.1 (2.1) |
| in-house with noise | 66.8 (2.5) | 91.5 (1.6) | 91.0 (2.0) | 91.2 (2.8) |
| field without noise | 74.8 (6.4) | 81.2 (9.3) | 86.1 (8.7) | 90.1 (4.0) |
| field with noise | 71.9 (2.2) | 92.4 (2.2) | 92.0 (2.9) | 94.4 (2.1) |
| actuators | 75.6 (8.2) | 86.9 (7.7) | 86.7 (8.9) | 92.9 (1.8) |
| mud | 77.9 (4.5) | 79.9 (9.6) | 81.8 (11.2) | 93.4 (2.2) |
| slope | 69.8 (15.2) | 69.1 (18.5) | 79.0 (15.8) | 82.6 (6.7) |
| slope + actuators | 67.4 (17.6) | 67.1 (20.2) | 76.3 (18.0) | 78.7 (7.7) |

**Predictions: 14 of 15 comparisons hold.**

- **B1 holds in all eight blocks.** `ss10_r` beats `mppi` by 11.3 to 24.4 points (all p < 10⁻¹²) and does not crash more in any. The concern noted before the exam did not materialise.
- **B2 holds in both.** `round8` beats `mppi` in our own simulator by 16.4 and 24.8 points.
- **B3 holds.** In the field without noise, `ss10_r` beats `round8_nocorr`: +4.0 points (p < 10⁻⁸) and less than half the crashes.
- **B4 holds in three of four.** On slope with actuators it only "replaces": +2.4 points, p = 0.086, although it crashes 2.3 times less (p < 10⁻¹⁵).

**Descriptive, not planned:**

- The correction explains a good part of the advantage over `round8` on the slope: without it the planner gains 9–10 points. With actuators and mud almost nothing changes.
- In our own simulator, `ss10_r` and `round8_nocorr` complete the same (p = 0.29 and 0.87). With noise, `ss10_r` crashes slightly more (2.8 against 2.0, p = 0.045).
- In the infeasible manoeuvres of our own simulator, `mppi` crashes less than `ss10_r` (1.5 against 6.9 %, p = 0.004; with noise, 4.2 against 8.8 %, p = 0.04).
- Outside our own simulator, `mppi` cannot be distinguished from `round8` in mud or on the two slopes (p ≥ 0.17).
- `mppi` fails mostly by getting stuck: 2582 of its 3254 failures in feasible manoeuvres reach 50 s without crashing, 3.3 m from the goal (median), after 4.4 replans on average and stopped 34 % of the time (9 % in those it completes). 17 % end without a Hybrid A\* path. It is also slower: when it and `ss10_r` complete the same manoeuvre, it takes 30.9 s against 22.8 s. How much it would gain with a longer limit has not been measured.
- Time per decision on CESGA: 83 ms `mppi`, 280 ms `round8_nocorr`.

**Limits:** the exam had already been used (rule 3). MPPI was tuned with five variants and we programmed it ourselves: it is a reasonable baseline, not the best possible MPPI.
