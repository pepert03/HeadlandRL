# Experiment 26 · Fewer crashes: a filter margin, and the latent policies inside the planner

**Question:** the latent model from experiment 25 completes as many manoeuvres as round eight without knowing the vehicle, but it crashes more and depends on the repetition. Can that be corrected without training anything, with one of these two things?

**Background.** Experiment 25 (not confirmed: 85.4 % against 83.8 % on `eval_set_v6`, crashing in 13.2 % against 8.2 %; repetitions between 81 % and 91 %). Requested on 2 December 2026: "improve it further".

## What is tested (fixed on 2 Dec 2026, before launching)

Nothing is trained. Three variants, all three with the models from experiment 25 (`runs/latent25`):

| Name | What it is |
|---|---|
| `lat5fm_pi` | the latent policy alone, as in experiment 25, but with the filter allowing more discrepancy (`sens=1`, the margin it is given when there is sensor noise). In experiment 24 it seemed to reduce the wheelbase error. 3 seeds |
| `oct_lat` | round eight with the 3 latent policies added to its pool (`rollout.py`, option `lat=`). The planner imagines each candidate with its simulator and several possible vehicles, as always, and chooses; the latent policies compete with the usual 80 |
| `oct0_lat` | the same on round eight without the learned correction (`oct_nocorr`), which in MuJoCo is the better of the two |

- **Why the hybrid:** it attacks both problems at once. The planner discards the candidate it imagines crashing (crashes), and it has all three repetitions to choose from (so it does not depend on one).
- **Why it may not work:** the planner's internal simulator does not have MuJoCo's physics. If it cannot tell when a latent policy does better, it will not choose it; and each decision takes longer.
- In the hybrid, the latent policies receive the filter's vehicle clipped to the training range and hold each command for 5 steps, as in training.
- There is no second batch: no option is tuned with the result in view.

## What it is compared against

`dev_set_v2`, `mj1` and `mj2` pooled, exact McNemar scenario by scenario. Usual criterion: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise.

- **Q1 · Does the filter margin help?** `lat5fm_pi` against `lat5f_pi`, seed by seed (seed 1 is the deciding one; 86.4 % and 10.8 % crashes).
- **Q2 · Do the latent policies help the planner?** `oct_lat` against `round8` (81.2 %; 8.6 %) and `oct0_lat` against `oct_nocorr` (87.0 %; 7.9 %).
- **Q3 · Is there a candidate for best model in this physics?** The candidate is the variant completing the most manoeuvres among those meeting all three conditions: it beats `round8` under the criterion; its crash percentage is not higher than that of `round8`, without a test (stricter than the criterion: experiment 25 taught that "indistinguishable" is not enough); and it does not "fall short" against `oct_nocorr`.
- **If there is a candidate,** it is confirmed once on a new exam (`eval_set_v7`, seed 2034, 1 200 scenarios), against `round8` (deciding, with the two manoeuvre and crash conditions above) and against `oct_nocorr` (reported).
- **Also given:** the time per decision, how often the planner chooses a latent policy and the breakdown by terrain.

**Caveats written before seeing anything:**

- In experiment 25, a 5-point advantage on this development set shrank to 1.6 on the exam. `round8` moves up and down 2–3 points between sets. Whatever comes out here is a hint until it is confirmed.
- Everything is still measured only in MuJoCo. The safety criterion under which round eight was adopted (in our own simulator) is not measured here.
- Before writing these rules a functional test was run with 10 scenarios from the development set, a pool of a single policy and a latent model from experiment 23: the planner chose the latent policy in a good share of the steps and completed 8 (6 without it), with 1 crash (0 without it). Nothing was changed as a result.

## Development result (3 Dec 2026)

**In one line:** the filter margin does not help; the latent policies inside the planner do: they add 4–5 points to both versions of round eight, and on the version without correction (`oct0_lat`) they do so without crashing more: 91.3 %.

All five exams finished correctly. `dev_set_v2`, `mj1` and `mj2` pooled, feasible manoeuvres completed and scenarios with a crash:

| Model | Completes | Crashes | Time per decision (median) |
|---|---|---|---|
| `round8` | 81.2 % | 8.6 % | 210 ms |
| `oct_nocorr` | 87.0 % | 7.9 % | 139 ms |
| `lat5f_pi` (experiment 25), seeds 0 / 1 / 2 | 82.5 / 86.4 / 90.1 % | 18.6 / 10.8 / 10.0 % | |
| `lat5fm_pi`, seeds 0 / 1 / 2 | 79.0 / 85.3 / 90.8 % | 20.8 / 11.9 / 8.2 % | |
| `oct_lat` | 86.1 % | 10.6 % | 243 ms |
| **`oct0_lat`** | **91.3 %** | **8.3 %** | 153 ms |

- **Q1 · Does the filter margin help? No: ties.** Seed 1: −1.1 points (26 scenarios for, 38 against, p = 0.17), crashes 11.9 % against 10.8 % (p = 0.10). The wheelbase error does drop (0.14 against 0.22), but it does not translate into better driving. The other seeds each go their own way: seed 0 gets worse (−3.5, p < 0.0001), seed 2 crashes less (8.2 % against 10.0 %, p = 0.0003).
- **Q2 · Do the latent policies help the planner? Yes in manoeuvres; in crashes it depends on the version.**
  - `oct0_lat` against `oct_nocorr`: **beats.** +4.4 points (64 / 17, p < 0.0001), crashes 8.3 % against 7.9 % (50 / 45, p = 0.68).
  - `oct_lat` against `round8`: +4.9 points (75 / 22, p < 0.0001), but crashes more (10.6 % against 8.6 %; 70 / 46, p = 0.032). By the criterion it is not "beats".
- **Q3 · Candidate: `oct0_lat`.** It beats `round8` (+10.1 points; 123 / 14, p < 0.0001), crashes in 8.3 % (not more than the 8.6 % of `round8`) and also beats `oct_nocorr`. `oct_lat` and `lat5fm_pi` (seed 1) are excluded for crashing more than `round8`.

**How much the planner uses the latent policies.** In half of the episodes it never chooses them (49 % in `oct0_lat`, 45 % in `oct_lat`); on average they drive 27 % and 19 % of the steps. They are not spread at random: in `oct0_lat`, episodes without a latent policy end well in 95.4 % (they are the easy ones), and those where it drives more than 60 % of the time, in 92.9 %. The worst are the intermediate ones (72 % when it drives between 20 % and 60 %), which are manoeuvres where the planner keeps switching candidate.

**By condition** (`round8` / `oct_nocorr` / `lat5f_pi` s1 / `oct_lat` / `oct0_lat`): `mj0` 89.9 / 90.9 / 88.1 / 95.7 / 96.5 %; `mj1` 88.8 / 90.9 / 88.3 / 93.9 / 95.7 %; `mj2` 73.6 / 83.1 / 84.5 / 78.4 / 87.0 %; `mj1s` 92.7 / 92.0 / 92.6 / 96.8 / 96.1 %. The improvement of `oct0_lat` appears on all four terrains, and on the first three with as many crashes as `oct_nocorr` or fewer (2.7 / 4.3 / 12.3 % against 3.8 / 4.8 / 11.0 %).

**By scenario type** (`round8` / `oct_nocorr` / `oct0_lat`): `id` 80.0 / 85.8 / 88.8 %; `ood_geometry` 93.7 / 98.3 / 99.6 %; `ood_dynamics` 70.1 / 80.8 / 87.5 %; `ood_joint` 89.0 / 92.8 / 94.9 %; `feasibility_edge` 61.5 / 63.5 / 80.2 %. It adds most in the edge scenarios, and that is also where it crashes most (22.0 %, against 19.0 % for `oct_nocorr` and 12.0 % for `round8`).

**The cost:** 14 ms more per decision (153 against 139), 10 %.

## Confirmation on `eval_set_v7` (fixed on 3 Dec 2026, before generating and launching it)

As written, it is confirmed once:

- **New exam:** `eval_set_v7`, generated like the previous ones (1 200 scenarios: 240 per family, 200 at the limit and 40 nominal; half left turns) with seed 2034, which has not been used. `mj1` and `mj2` pooled.
- **Model:** `oct0_lat`, as is, with the three latent policies from experiment 25.
- **Deciding comparison:** against `round8`. It is confirmed if it completes at least 1.5 points more with p < 0.05 **and** its crash percentage is not higher than that of `round8` (without a test: a single percentage point above is already "not confirmed").
- **Also reported, without deciding anything:** against `oct_nocorr`, with the usual criterion.
- **It does not by itself change the project's best model:** it is still measured only in MuJoCo, and the safety criterion under which round eight was adopted (in our own simulator) is not measured here.

## Confirmation result (3 Dec 2026)

**In one line: not confirmed, because of crashes.** The manoeuvres are confirmed comfortably (90.6 % against 82.9 %), but `oct0_lat` crashes in 9.8 % of the scenarios and `round8` in 8.1 %.

The exam and the six jobs finished correctly. `eval_set_v7` (1 073 feasible scenarios out of 1 200), `mj1` and `mj2` pooled:

| Model | Completes | Crashes | Time per decision (median) |
|---|---|---|---|
| `round8` | 82.9 % | 8.1 % | 215 ms |
| `oct_nocorr` | 86.0 % | 9.0 % | 132 ms |
| `oct0_lat` | **90.6 %** | 9.8 % | 154 ms |

- **Against `round8` (deciding): not confirmed.** +7.7 points (213 scenarios for, 47 against, p < 0.0001), but it crashes more: 9.8 % against 8.1 %. The rule was "not higher, without a test"; moreover here the difference is distinguishable from chance (151 / 110, p = 0.013).
- **Against `oct_nocorr` (reported): beats.** +4.6 points (126 / 28, p < 0.0001), crashes 9.8 % against 9.0 % (107 / 88, p = 0.20). It is the same advantage as in development (+4.4).
- **What did not repeat is the starting point.** In development `oct_nocorr` crashed slightly less than `round8` (7.9 % against 8.6 %); on this exam, slightly more (9.0 % against 8.1 %). The latent policies add another 0.8 points of crashes (in development, 0.4), indistinguishable from chance.
- **By terrain:** `mj1` 95.6 % (5.5 % crashes) against 90.6 % (4.2 %) for `round8`; `mj2` 85.6 % (14.2 %) against 75.1 % (12.1 %).
- **By scenario type** (`round8` / `oct_nocorr` / `oct0_lat`, with crashes in brackets): `id` 82.8 (8.5) / 86.2 (7.9) / 91.5 (7.5) %; `ood_geometry` 89.1 (4.0) / 92.7 (4.8) / 95.6 (3.5) %; `ood_dynamics` 79.1 (6.9) / 83.0 (8.1) / 86.8 (9.8) %; `ood_joint` 91.4 (3.5) / 93.1 (4.0) / 95.2 (3.1) %; `feasibility_edge` 58.1 (17.8) / 61.1 (21.0) / 75.8 (27.8) %. In three of the five families it crashes less than `round8`. The excess crashes are in the edge scenarios (10 points more) and in the unseen vehicles (3 points more).
- **Use of the latent policies:** the same as in development (27 % of the steps; in 49 % of the episodes, never).

## Conclusion

- **Round eight is still the best adopted model.** `oct0_lat` completes 8 points more manoeuvres in MuJoCo, confirmed, but it does not pass the crash condition.
- **What is established:** the latent model's policies, as candidates for the planner, add 4–5 points of manoeuvres to the version without correction with no distinguishable increase in crashes, on two different sets and with 10 % more compute time. It is the first time something learned as a world model improves on the hand-written model.
- **Giving the filter a margin does not help** the latent model on its own.
- **Where the crash problem lies:** in the edge scenarios. There the latent policies complete many manoeuvres nobody else completes, and crash in others. The planner chooses them because its internal simulator does not see that crash coming.
- **Nothing has been touched after seeing the exam.** `eval_set_v7` is now used.

## Usage

```bash
sbatch --job-name=hib26 --array=0-4 --export=ALL,TASKS=cluster/tasks/hyb26_dev.txt cluster/task_batch.sbatch
# confirmation: new exam and exams
sbatch --job-name=gen7 --array=0 --export=ALL,TASKS=cluster/tasks/hyb26_v7_gen.txt cluster/task_batch.sbatch
sbatch --job-name=hib26c --array=0-5 --export=ALL,TASKS=cluster/tasks/hyb26_conf.txt cluster/task_batch.sbatch
```

The exams are stored in `runs/latent21/lat5fm_pi_s<n>/` and in `runs/hybrid26/`.
