# Experiment 36 · Final exam for the paper

**Purpose.** Today the paper's figures come from different exams:

- some from `eval_set_v8` to `v11`, each used to confirm a single thing;
- others from `dev_set_v2`, which is heavily used;
- and the comparison in our own simulator has only been measured in development.

This experiment examines **once only**, on an exam nobody has touched (`eval_set_v12`), all the systems of the work under the same conditions. The paper's main table comes from here.

**Background.** Requested on 9 Dec 2026 with "Yes", in answer to "Shall I prepare the final exam on `eval_set_v12` before you start the paper?". Nothing is trained.

## What is examined (fixed on 9 Dec 2026, before launching)

**The exam:** `eval_set_v12`, seed 2039: 1 200 scenarios, of which 1 070 are feasible manoeuvres. It was built in experiment 34 and has not been used: 34 and 35 ended without a candidate.

**The systems:**

| Name | What it is | Source |
|---|---|---|
| `classical` | Hybrid A* and a path tracker, with nothing learned | baseline |
| `fpert` | a single learned policy (the F_pert student), without a planner | steps B–F |
| `round8` | a planner choosing among learned policies, with a particle filter: the adopted model | experiments 10–13 |
| `cp10_v4a` | ensemble of 3 world models that imagine and veto, with a particle filter | experiment 27 |
| `ss10_r` | ensemble of 3 world models with memory, trained with noise, and the stopping rule based on the crash warning | experiments 31 and 33 |
| `nostop_ss10` | the same without stopping rule | to measure what the rule does |

**The conditions:** 11. The first four in our own simulator; the rest in MuJoCo.

| Group | Conditions |
|---|---|
| Our own simulator (where `round8` was developed) | `base`, `sensors` (noise), `held_out` (faulty actuators), `both` |
| MuJoCo, field terrain (where the world models were trained) | `mj1`, `mj2` (hard), `mj1s` (noise) |
| MuJoCo, physics no model has seen (experiments 34 and 35) | `mjr` (actuators), `mjb` (mud), `mjl` (slope), `mjlr` (slope and actuators) |

**Everything goes to `runs/final36/<system>/<condition>/exam_eval_set_v12/`.** The tables are produced by `analyse.py`, written and tested before launching with the development results.

## Rules (fixed on 9 Dec 2026, before launching)

- **The usual criteria**, scenario by scenario (exact McNemar):
  - **beats:** completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05;
  - **falls short:** completes fewer with p < 0.05;
  - **replaces:** does not "fall short", is not more than 2 points below and does not crash more with p < 0.05;
  - **does not replace:** the rest (for example, ties in manoeuvres and crashes more).
- **Blocks:**

  | Block | Conditions |
  |---|---|
  | in-house without noise | `base` + `held_out` |
  | in-house with noise | `sensors` + `both` |
  | field without noise | `mj1` + `mj2` |
  | field with noise | `mj1s` |
  | actuators, mud, slope, slope + actuators | each one separately |

- **The paper's claims and what I predict,** written with what was seen in development:

  | Claim | Comparison | Blocks | Prediction |
  |---|---|---|---|
  | **A1** | `ss10_r` against `round8` | field | beats without noise; replaces with noise |
  | **A2** | `ss10_r` against `round8` | the four unseen physics | beats in all four |
  | **A3** | `ss10_r` against `round8` | our own simulator | does not replace in either: ties in manoeuvres and crashes more |
  | **A4** | `ss10_r` against `cp10_v4a` | field | replaces in both (the memory does the same as the particle filter) |
  | **A5** | `round8` against `classical` | all | beats in all |
  | **A6** | `ss10_r` against `classical` | all | beats in all |

- **Also reported, without a verdict:**
  - `fpert` in all conditions;
  - the stopping rule (`ss10_r` against `nostop_ss10`): how much it costs in feasible manoeuvres and how many crashes it removes in the infeasible ones, in each block;
  - 95 % confidence intervals (Wilson) for each figure (`table.csv`).
- **The exam is used once.** It is not repeated, no system is changed and no condition is removed after seeing the results.
- **If a claim does not hold,** the paper presents it as not confirmed, with the figures from this exam.
- **If an exam fails for a technical reason** (CESGA storage, for example), it is relaunched as is. That is stated in the status.
- **Adoption:** this exam does not by itself change the adopted model (`round8`). Which system is the paper's "proposal" depends on the safety criterion, pending with the supervisors (A3 and the stopping rule).

## Caveats (written before launching)

- **There are many comparisons.** The six claims are written beforehand; the rest is descriptive and no multiple-comparison correction is applied to it.
- **The predictions come from what was seen in development,** with these same systems. This exam confirms or not what has already been seen; it does not discover anything new.
- **I defined the unseen physics myself,** and the stopping rule was chosen in the field. The slope has already been looked at a lot in development (experiments 34 and 35).
- **The world models were trained only in MuJoCo;** `round8` was developed in our own simulator. Each one plays at home in one group.
- **A single ensemble per system,** without repeating training with other seeds: the variation between training runs is not measured here.
- **Everything is simulation** and the noise is white.

## Result (10 Dec 2026)

The 34 jobs (`12482322`) finished without failures. The full tables, with the p-values, are in `result.md`; the figures with 95 % intervals, in `table.csv`.

**All six claims hold.** A1 comes out even better than predicted: with noise, the world model beats round eight instead of only replacing it.

| Claim | Blocks | Result |
|---|---|---|
| **A1** `ss10_r` against `round8`, field | without noise | **beats**: 90.1 against 81.2 % (p < 10⁻³⁰); crashes in 4.0 against 9.3 % of scenarios |
| | with noise | **beats** ("replaces" was predicted): 94.4 against 92.4 % (p = 0.015); crashes 2.1 against 2.2 % |
| **A2** `ss10_r` against `round8`, unseen physics | actuators | **beats**: 92.9 against 86.9 %; crashes 1.8 against 7.7 % |
| | mud | **beats**: 93.4 against 79.9 %; crashes 2.2 against 9.6 % |
| | slope | **beats**: 82.6 against 69.1 %; crashes 6.7 against 18.5 % |
| | slope + actuators | **beats**: 78.7 against 67.1 %; crashes 7.7 against 20.2 % |
| **A3** `ss10_r` against `round8`, our own simulator | without noise | **does not replace**: 91.1 against 91.5 % (p = 0.53), but crashes more: 2.1 against 1.2 % (p = 0.015) |
| | with noise | **does not replace**: 91.2 against 91.5 % (p = 0.57); crashes 2.8 against 1.6 % (p = 0.001) |
| **A4** `ss10_r` against `cp10_v4a`, field | without noise | **replaces**: 90.1 against 90.0 %; crashes less: 4.0 against 6.9 % (p < 10⁻⁷) |
| | with noise | **replaces**: 94.4 against 93.0 % (p = 0.07); crashes less: 2.1 against 4.0 % (p = 0.003) |
| **A5** `round8` against `classical` | all eight | **beats** in all, by 24 to 48 points |
| **A6** `ss10_r` against `classical` | all eight | **beats** in all, by 36 to 49 points |

**Feasible manoeuvres completed, by condition** (% of scenarios with a crash in brackets):

| Condition | classical | policy alone | round8 | `cp10_v4a` | `ss10_r` | `nostop_ss10` |
|---|---|---|---|---|---|---|
| in-house | 45.3 (47.5) | 64.6 (37.5) | 92.5 (0.3) | 91.2 (3.0) | 93.2 (1.5) | 94.8 (4.2) |
| in-house + noise | 45.8 (46.4) | 65.6 (37.2) | 92.2 (1.0) | 92.0 (3.8) | 92.6 (2.0) | 94.6 (4.8) |
| in-house + actuators | 41.9 (48.7) | 60.5 (41.0) | 90.5 (2.1) | 88.7 (5.1) | 89.0 (2.8) | 91.3 (5.2) |
| in-house + noise + actuators | 40.3 (49.9) | 60.8 (40.4) | 90.8 (2.2) | 89.0 (5.4) | 89.7 (3.7) | 91.8 (6.4) |
| MuJoCo field | 47.8 (45.8) | 61.6 (39.8) | 89.6 (4.5) | 93.3 (3.8) | 94.2 (1.5) | 96.4 (4.1) |
| MuJoCo hard field | 45.3 (45.8) | 56.5 (43.5) | 72.8 (14.2) | 86.7 (10.0) | 86.0 (6.6) | 89.1 (10.0) |
| MuJoCo field + noise | 45.6 (46.7) | 63.8 (38.2) | 92.4 (2.2) | 93.0 (4.0) | 94.4 (2.1) | 96.2 (5.0) |
| actuators (new) | 46.4 (47.7) | 57.0 (43.2) | 86.9 (7.7) | 90.6 (6.4) | 92.9 (1.8) | 95.1 (4.6) |
| mud (new) | 49.1 (45.2) | 62.2 (39.2) | 79.9 (9.6) | 92.1 (6.2) | 93.4 (2.2) | 95.9 (5.3) |
| slope (new) | 43.6 (49.5) | 54.3 (46.3) | 69.1 (18.5) | 85.0 (13.0) | 82.6 (6.7) | 90.5 (10.6) |
| slope + actuators (new) | 42.7 (50.0) | 51.6 (47.8) | 67.1 (20.2) | 82.2 (15.3) | 78.7 (7.7) | 88.5 (11.5) |

**Descriptive, without a verdict:**

- **The policy alone** (`fpert`) completes 52 to 66 % and crashes in almost all the infeasible manoeuvres: it does not know how to stop.
- **The classical one** completes 40 to 49 %, as in development (51 % in the field).
- **The stopping rule** (`ss10_r` against `nostop_ss10`):
  - in the field, our own simulator, actuators and mud, it costs 1.8 to 2.6 points of feasible manoeuvres and lowers crashes in the infeasible ones from 26–36 % to 7–11 %;
  - on the slope it costs much more, 8 to 10 points, as already seen in experiments 34 and 35.

## Conclusion

- **The paper's main table comes from here,** and it matches everything seen in development.
- **The world model with memory and stopping rule (`ss10_r`):**
  - in MuJoCo it is the best system in the field and in the four physics it has not seen: it completes more and crashes less than round eight;
  - in our own simulator, where round eight was developed, it ties in manoeuvres but crashes slightly more (2.1 against 1.2 % without noise).
- **Which system is the paper's "proposal"** is still pending with the supervisors, because it depends on the safety criterion. This exam provides the figures to decide it.
- **The slope is the honest limitation:** there the stopping rule loses many feasible manoeuvres.

## Status (10 Dec 2026): finished

- Launched on 10 Dec at 00:18 (requested with "Yes, launch it"): `12482322_[0-33]`, all 34 completed without relaunching anything.
- **`eval_set_v12` is now used.** The next unused exam would be `eval_set_v13`, which is not built.

## Usage

```bash
python experiments/36_final_exam/tasks.py
sbatch --job-name=lat36p --time=01:00:00 --export=ALL,TASKS=cluster/tasks/lat36_test.txt cluster/task_batch.sbatch
sbatch --job-name=lat36 --array=0-33 --export=ALL,TASKS=cluster/tasks/lat36_final.txt cluster/task_batch.sbatch
python experiments/36_final_exam/analyse.py      # table.csv and result.md in this folder
```
