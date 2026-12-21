# 10 · Rollout: imagine before acting

**Idea.** F_pert decides each command by looking only at the present. Here, every 0.5 s, the vehicle imagines in an **internal simulator** how the manoeuvre would end with several candidate policies, and drives with the one that ends best. The internal simulator only uses what the vehicle truly knows:
- the vineyard map;
- the vehicle estimated by the F_pert student.

It does not know the unmodelled dynamics.

**Why (11 Nov 2026).**
- Estimating the vehicle better does not raise success: the limit is in the policy (8 November).
- The 10 repetitions of F_pert fail on different scenarios. If the one that succeeds were used in each scenario, 85 % of the feasible manoeuvres would be completed without perturbations (83 % with medium and 79 % with maximum perturbations), against 58 % for a single one. Choosing among 3 repetitions, 76 %.
- The latent world model (experiment 04) predicts collisions well, but was of no use for planning: MPPI, with a 2 s horizon, does not see the end of the manoeuvre. Here the manoeuvre is imagined to the end with the nominal physical model, the same one the classical solution uses.
- This is Bertsekas's **rollout** (*Lessons from AlphaZero for Optimal, Model Predictive, and Adaptive Control*, 2022): a policy trained offline is improved online by simulation. With several base policies and an exact model, the result is never worse than that of the best of them alone (cost improvement property).

## How it works

Code: `rollout.py` and `simulator.py`.

1. Every `every` = 5 steps (0.5 s), the internal simulator copies the vehicle state: position, speed, steering and gear.
2. It simulates every candidate at once until the end of the manoeuvre (at most 30 s):
   - the E_pert policies of the pool, the repetition's own one first, all with the student's estimate;
   - (optional) its own policy with command perturbations over the next 2 s;
   - stopping and staying stopped.
3. It scores each ending, in this order:
   - success (the one with the most clearance to the limits wins);
   - time-out (the one that ends closest to the goal wins);
   - collision (the one that collides latest wins).

   It keeps the current candidate if it is not worse than the best by more than 0.05.
4. It drives with the chosen one until the next decision, with the student's estimate updated at every step.

**Accuracy of the internal simulator.** Without unmodelled dynamics, it reproduces the exam's simulator step by step (`tests/test_rollout.py`). Depending on the variant, the model is:
- **exact**, with the true vehicle (oracle) and level 0;
- **approximate**, with the student's estimate;
- **wrong**, with unmodelled dynamics. Replanning every 0.5 s partly corrects it.

## Variants

| Name | Pool | Other candidates | Internal model |
|---|---|---|---|
| `all` | the 10 E_pert | stop | estimated vehicle (deployable) |
| `own_noise` | its own only | 8 perturbations + stop | estimated vehicle (deployable) |
| `oracle_all` | the 10 E_pert | stop | true vehicle (ceiling) |

```bash
sbatch --array=0-9 --export=ALL,NAME=all,SPEC="pool=all" cluster/rollout.sbatch
sbatch --array=0-9 --export=ALL,NAME=own_noise,SPEC="pool=own:noise=8" cluster/rollout.sbatch
sbatch --array=0-9 --export=ALL,NAME=oracle_all,SPEC="pool=all:oracle=1" cluster/rollout.sbatch
uv run python experiments/10_rollout/analyse.py all
```

## Criterion (fixed before the exam)

- **Improves** if it beats F_pert in success on feasible scenarios (Welch, p < 0.05) at some level of unmodelled dynamics without getting worse at any. The oracle variant is compared with E_pert.
- **Secondary:** collisions, infeasible scenarios recognised (not colliding) and computation time per decision, which must fit within the 0.5 s between decisions.

## Second round (fixed on 11 Nov, before seeing the calibration)

Two ideas to get past the ceiling of the first round:

1. **A larger pool.** Besides the 10 E_pert, other already-trained oracles with the same observation and the same network are added: A-RMA (`E_pert_arma`), long training (`E_pert_extended`), the re-fitted smooth ones (`E_pert_smooth_ft`, `E_pert_smooth2_ft`), the one with the margin path (`E_pert_margin`) and E without perturbations. If the one that succeeds were used in each scenario, with the 10 E_pert 84 % of the exam would be completed without perturbations; with 70 policies, 90 %.
2. **Imagining several vehicles** (`hypotheses=4`). Each candidate is simulated with the nominal vehicle and with 4 unmodelled dynamics drawn at the start of the episode, at the training level (0.5). It is scored with the mean. It looks for manoeuvres that work even if the vehicle is not exactly the estimated one.

| Name | Pool | Hypotheses |
|---|---|---|
| `all` (reference) | 10 E_pert | no |
| `all_hyp` | 10 E_pert | 4 + the nominal |
| `large` | 10 E_pert + A-RMA + long + smooth_ft (40) | no |
| `huge` | the 40 + smooth2_ft + margin + E (70) | no |

- **Selection rule.** Chosen on the training library (400 scenarios, level 0.5, seeds 0–2; `ROOT=runs/rollout_calib`). Among the variants with a mean decision time of 500 ms or less, the one with the highest success wins. If a cheaper one is within 1 point of it, the cheaper one is chosen. If `all` wins, there is no new exam.
- **Exam criterion:** the chosen one improves if it beats `all` in success on feasible scenarios (Welch, p < 0.05) at some level without getting worse at any.

**Calibration (11 Nov; library, level 0.5, seeds 0–2).** F_pert alone completes 70.2 %.

| Variant | Success | Collisions | ms per decision |
|---|---|---|---|
| `all` | 76.4 % | 5.2 % | 96 |
| `all_hyp` | 77.7 % | 2.6 % | 257 |
| `large` | 80.6 % | 4.2 % | 171 |
| **`huge`** | **82.5 %** | 3.8 % | 271 |

The rule chooses `huge`.

**Exam of `huge` (10 seeds): meets the criterion.** It beats `all` at all three levels.

| Level | F_pert | `all` | `huge` | p (against `all`) | Collisions of `huge` |
|---|---|---|---|---|---|
| 0 | 58.1 % | 80.4 % | **84.9 %** | 2e-7 | 6.1 % |
| 0.5 | 57.9 % | 76.8 % | **79.9 %** | 4e-5 | 7.6 % |
| 1 | 53.2 % | 71.7 % | **74.7 %** | 2e-5 | 8.2 % |

Each decision takes about 270 ms.

## Third round: 70 policies imagining several vehicles (fixed on 12 Nov, before launching)

`huge_hyp` combines the 70-policy pool with `hypotheses=4`. Simulating all 70 with 5 vehicles each does not fit in 500 ms, so it is done in two stages (`filt=8`):
1. The 70 policies and stop, with the estimated vehicle (like `huge`).
2. The best 8, the current one and stop, also with 4 unmodelled dynamics drawn at the start of the episode (level 0.5). Only those are eligible, and their score is the mean of the 5 simulations.

- **Settings fixed in advance:** 8 finalists and 4 hypotheses. If the mean decision time exceeds 500 ms, only the number of finalists is reduced, without looking at results.
- **Criterion:** it improves if it beats `huge` in success on feasible scenarios (Welch, p < 0.05) at some level without getting worse at any. Secondary: collisions.
- It is also measured on the library (level 0.5, seeds 0–2), to compare it with the second-round calibration.

```bash
sbatch --array=0-9 --export=ALL,NAME=huge_hyp,SPEC="pool=all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E:hypotheses=4:filt=8" cluster/rollout.sbatch
```

**Result (12 Nov, 10 seeds): meets the criterion.** It beats `huge` with medium and maximum perturbations, and without them it does not get significantly worse. Each decision takes about 420 ms.

| Level | `huge` | `huge_hyp` | p | Collisions: `huge` → `huge_hyp` | Infeasible recognised |
|---|---|---|---|---|---|
| 0 | 84.9 % | 84.4 % | 0.38 | 6.1 % → 5.2 % | 87.6 % → 91.4 % |
| 0.5 | 79.9 % | **81.1 %** | 0.047 | 7.6 % → **5.1 %** (p = 0.010) | 84.8 % → **91.0 %** |
| 1 | 74.7 % | **76.7 %** | 0.0006 | 8.2 % → **6.2 %** (p = 0.029) | 85.9 % → **93.1 %** |

- On the library it had come out half a point below `huge` (82.0 % against 82.5 %), with fewer collisions (2.9 % against 3.8 %). The advantage in the exam is mostly at level 1, beyond training.
- Three exam tasks failed because of a CESGA disk error ("Permission denied" when launching `uv`) and were relaunched unchanged.

## Fourth round: identifying the vehicle while driving (fixed on 12 Nov, before calibrating)

**Diagnosis** (library, 10 policies, 3 seeds). How much is imagining with the right vehicle worth? Option `model`, which changes only the internal simulator:

| Internal simulator | Policies receive | Level 0 | Collisions | Level 0.5 | Collisions |
|---|---|---|---|---|---|
| student's vehicle (`all`) | student's estimate | 80.7 % | 3.9 % | 76.4 % | 5.2 % |
| true vehicle (`model=real`) | student's estimate | 82.2 % | 0.1 % | 79.6 % | 1.5 % |
| true vehicle and its unmodelled dynamics (`model=real_unmodelled`) | student's estimate | – | – | 79.8 % | 0.1 % |
| true vehicle (`oracle=1`) | true vehicle | 83.8 % | 0.0 % | 79.8 % | 1.3 % |

Imagining with the right vehicle is worth 1.5 to 3.2 points and almost eliminates collisions. Also giving it to the policies only helps without perturbations (+1.6).

**Identification** (`identifier.py`). A particle filter: each particle is a possible vehicle, with 4 vehicle parameters and 6 of the unmodelled dynamics.
- At each step it compares what each particle would have done with what the vehicle did, using the same equations as the environment. With the true vehicle, the prediction is exact: `tests/test_rollout.py`.
- Before each decision it moves the particles with Metropolis-Hastings over everything seen (resample-move).
- Understeer cannot be distinguished from the wheelbase from the motion, so the effective wheelbase, L / (1 − understeer), is estimated.
- The model tolerance was chosen with F_pert driving 30 library scenarios: with one 3 times smaller it gets it right later.

Estimation error (0 = exact, 1 = the whole training range), student → filter:

| Level | Delays and max steering, at 3 s | At 10 s | Effective wheelbase, at 3 s | At 10 s |
|---|---|---|---|---|
| 0 | 0.05 → 0.04 | 0.11 → **0.02** | 0.14 → 0.06 | 0.13 → **0.03** |
| 0.5 | 0.06 → 0.07 | 0.10 → **0.04** | 0.15 → 0.11 | 0.18 → **0.05** |
| 1 | 0.08 → 0.07 | 0.11 → **0.04** | 0.26 → 0.15 | 0.28 → **0.09** |

- The student only sees the last 3.2 s and its error grows over time. The filter accumulates everything seen and its error goes down.
- The student is better at estimating the maximum steering angle during the first seconds.

**Variants** (70-policy pool, like `huge`):

| Name | Internal simulator | Policies receive |
|---|---|---|
| `huge_map` | the most probable vehicle according to the filter | student's estimate |
| `huge_filter` | the most probable one and 4 filter samples (two stages, 8 finalists, like `huge_hyp`) | student's estimate |
| `huge_filter_mu` | like `huge_filter` | filter mean |

- **Selection rule** (library, seeds 0–2, levels 0 and 0.5): the mean of the two levels is used, because according to the diagnosis identification is worth a different amount at each. Among the variants with a mean decision time of 500 ms or less, the one with the highest success wins; if a cheaper one is within 1 point, the cheaper one is chosen. If none beats `huge_hyp`, there is no new exam. If one exceeds 500 ms, it is repeated with 256 particles without looking at its success.
- **Exam criterion:** the chosen one improves if it beats `huge_hyp` in success on feasible scenarios (Welch, p < 0.05) at some level without getting worse at any. Secondary: collisions and vehicle-estimate error (`filter_err`, `err_student` in `episodes.csv`).
- Before launching, the internal simulator was sped up (same operations with fewer numpy calls). It reproduces the previous version bit for bit, and the calibration of `all_hyp`.

```bash
R=all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E
sbatch --array=0-2 --export=ALL,NAME=huge_filter,SPEC="pool=$R:model=filt:hypotheses=4:filt=8",ROOT=runs/rollout_calib,EVAL=data/eval/selector_lib_v1.json,LEVELS="0 0.5" cluster/rollout.sbatch
```

**Calibration (12 Nov; library, seeds 0–2).** All three variants fit within 500 ms.

| Variant | Level 0 | Level 0.5 | Mean | Collisions (0 / 0.5) | ms per decision |
|---|---|---|---|---|---|
| `huge_hyp` (reference) | 85.0 % | 82.0 % | 83.5 % | 2.1 % / 2.9 % | 418 |
| `huge_map` | 85.8 % | 82.8 % | 84.3 % | 0.6 % / 0.8 % | 285 |
| `huge_filter` | 86.8 % | 84.1 % | **85.4 %** | 0.9 % / 0.5 % | 478 |
| `huge_filter_mu` | 86.4 % | 83.5 % | 85.0 % | 1.0 % / 0.3 % | 413 |

- The most successful is `huge_filter`. `huge_filter_mu` is 0.46 points behind and cheaper, so **the rule chooses `huge_filter_mu`**. Both perform the same computation; the time difference is probably due to the speed of the CESGA nodes. The rule is applied as written.
- It beats `huge_hyp` (85.0 % against 83.5 %): it goes on to the exam.
- At the end of the episode, the filter's estimation error is 0.03, against 0.19–0.20 for the student.
- Before the calibration there was a local test with 10 policies on 100 library scenarios (seed 0, level 0.5), only to look for bugs. Results: `all` 78 %, filter with samples 82 %, most probable only 79 %, true vehicle 83 %. Nothing was changed after seeing it.

```bash
sbatch --array=0-9 --export=ALL,NAME=huge_filter_mu,SPEC="pool=$R:model=filt:hypotheses=4:filt=8:mu_pol=filt" cluster/rollout.sbatch
uv run python experiments/10_rollout/analyse.py huge_filter_mu --against huge_hyp
```

**Exam of `huge_filter_mu` (12 Nov, 10 seeds): meets the criterion at all three levels.**

| Level | F_pert | `huge_hyp` | **`huge_filter_mu`** | p | Collisions: `huge_hyp` → filter | Infeasible recognised |
|---|---|---|---|---|---|---|
| 0 | 58.1 % | 84.4 % | **89.0 %** | 1·10⁻⁷ | 5.2 % → **0.7 %** | 91.4 % → 100 % |
| 0.5 | 57.9 % | 81.1 % | **84.8 %** | 4·10⁻⁷ | 5.1 % → **0.3 %** | 91.0 % → 97.2 % |
| 1 | 53.2 % | 76.7 % | **80.5 %** | 6·10⁻⁷ | 6.2 % → **0.3 %** | 93.1 % → 96.6 % |

- **It gains mostly with new vehicles**, where the student estimates worse:
  - success with out-of-distribution dynamics: 69 % → 79 % without perturbations and 61 % → 74 % with the maximum ones;
  - final estimation error there: 0.39–0.42 for the student against 0.06–0.08 for the filter.
- **It also gains in the boundary cases** without perturbations (67 % → 76 %; only 17 scenarios). With maximum perturbations it improves neither in-distribution nor in the boundary cases.
- **Cost:**
  - more time-outs with maximum perturbations (17.2 % → 19.5 %, p = 0.0009): it stops more often instead of taking risks;
  - 450–465 ms per decision, within the 500 ms.
- At the end of the episode, the vehicle-estimate error over the whole exam is 0.05–0.06 with the filter, against 0.30–0.32 for the student.
- Same caveat as in the previous rounds: the 10 seeds share the 70 policies, so their spread underestimates the real variability.

## First-round results (10 seeds)

| Variant | Level 0 | Level 0.5 | Level 1 | Collisions (level 0) |
|---|---|---|---|---|
| F_pert | 58.1 % | 57.9 % | 53.2 % | 39.5 % |
| `own_noise` | 57.9 % | 56.3 % | 51.8 % | 5.6 % |
| `all` | 80.4 % | 76.8 % | 71.7 % | 5.4 % |
| `all_no_stopping` | 82.6 % | 78.9 % | 74.0 % | 21.1 % |
| `oracle_all` (against E_pert: 57.1 / 57.6 / 53.8 %) | 84.4 % | 82.0 % | 75.7 % | 0.0 % |

`all` meets the criterion at all three levels (Welch against F_pert, p < 0.0003).

## Caveats

- `all` uses the 10 policies in all its repetitions. Its 10 repetitions only change the estimating student and the default policy, so their spread underestimates the real variability. The repetitions of `own_noise` are independent.
- Before the full exam, a local test of `all` was run (seed 0, level 0, on the exam) with the settings already fixed: a decision every 5 steps, a horizon of 300 and a hysteresis of 0.05. Nothing was changed after seeing it.

## Fifth round: recovery manoeuvres instead of staying stopped (fixed on 12 Nov, before calibrating)

**Why.** With `huge_filter_mu`, almost all failures in feasible scenarios are time-outs: on the library, 151 of 163 without perturbations. In 135 of them the vehicle is stopped for more than 90 % of the episode, because at the start it predicts that all 70 policies would fail.

**Ceiling** (library, seed 0; scenarios stuck in this way; true vehicle in the simulator). From the initial state, 18 manoeuvres were imagined: speed forwards or backwards, steering to one side, straight or to the other side, for 1, 2 or 3 s. Each was followed by each policy. Scenarios solved:

| Level | Stuck | No manoeuvre | All 18, best 8 policies | Reversing for 2–3 s (6), best 8 | All 18, all 70 policies |
|---|---|---|---|---|---|
| 0 | 45 | 3 | 30 | 28 | 35 |
| 0.5 | 58 | 4 | 41 | 38 | 46 |

Reversing for 2–3 s and relaunching a policy is almost always enough. Moving forwards almost never helps. Reversing for 1 s is almost entirely spent on the gear change.

**How** (`recup=1`). If the choice would be to stop, the manoeuvres are also imagined, each followed by the `recovery_k` = 8 policies with the best score from the current state. The evaluation is the usual one: the most probable vehicle and then 4 filter samples for the finalists. If any beats stopping (with the usual hysteresis), the manoeuvre is executed and then its policy, replanning every 0.5 s as usual. What is imagined matches what is executed: `test_imagined_recovery_matches_executed`.

| Name | Base | Manoeuvres |
|---|---|---|
| `recovery_all` | `huge_filter_mu` | all 18 (`manoeuvres=all`) |
| `recovery_reverse` | `huge_filter_mu` | reversing for 2 or 3 s, 6 (`manoeuvres=reverse23`) |

- **Selection rule** (as in the fourth round): library, seeds 0–2, mean of levels 0 and 0.5. Among those at 500 ms or less, the one with the highest success; if a cheaper one is within 1 point, the cheaper one. If none beats `huge_filter_mu` (85.0 %), there is no exam. If any exceeds 500 ms, it is repeated with `recovery_every=2` (look for recoveries at most every 1 s while still stopped) without looking at its success.
- **Exam criterion:** it improves if it beats `huge_filter_mu` in success on feasible scenarios (Welch, p < 0.05) at some level without getting worse at any. Secondary: collisions and time-outs.

**Calibration (12 Nov; library, seeds 0–2):**

| Variant | Level 0 | Level 0.5 | Mean | Collisions | Stopped | ms per decision |
|---|---|---|---|---|---|---|
| `huge_filter_mu` (reference) | 86.4 % | 83.5 % | 85.0 % | 1.0 % / 0.3 % | 13–15 % | 413 |
| `recovery_all` | 95.8 % | 93.5 % | **94.6 %** | 0 % | 3–4 % | 475 |
| `recovery_reverse` | 94.8 % | 92.8 % | 93.8 % | 0 % | 4–5 % | 475 |

- The rule chooses **`recovery_reverse`**: it is 0.87 points behind the best and somewhat cheaper (almost equal times). It beats the reference by almost 9 points and goes on to the exam.
- **Caveat:** since the policies receive the filter's estimate (`mu_pol=filt`), the seeds barely differ. Only the order of the pool and the starting policy change, so they give almost identical results. The exam p-values across seeds must be read with that in mind: they measure little more than the variation across scenarios of a single system.

```bash
sbatch --array=0-9 --export=ALL,NAME=recovery_reverse,SPEC="pool=$R:model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:manoeuvres=reverse23" cluster/rollout.sbatch
```

**Exam of `recovery_reverse` (12 Nov, 10 seeds): meets the criterion at all three levels.**

| Level | `huge_filter_mu` | **`recovery_reverse`** | Scenarios, seed 0: wins / losses (McNemar) | Collisions | Time-out | Infeasible recognised |
|---|---|---|---|---|---|---|
| 0 | 89.0 % | **95.2 %** | 18 / 1 (p = 8·10⁻⁵) | 0.7 % → 0.3 % | 10.3 % → 4.4 % | 100 % → 100 % |
| 0.5 | 84.8 % | **92.0 %** | 20 / 1 (p = 2·10⁻⁵) | 0.3 % → 0.6 % | 15.2 % → 8.0 % | 97.2 % → 93.8 % |
| 1 | 80.5 % | **87.5 %** | 19 / 0 (p = 4·10⁻⁶) | 0.3 % → 0.3 % | 19.5 % → 12.5 % | 96.6 % → 96.6 % |

- The Welch p-values across seeds (10⁻²¹–10⁻²⁷) are not informative, because the seeds are almost identical (see the calibration caveat). That is why the paired test over scenarios is given.
- **Cost:** with medium perturbations, in 2 infeasible scenarios the recovery manoeuvre ended in a collision. Each decision takes about 465 ms.
- The seed-4 task failed because of the CESGA disk error ("Permission denied" when launching `uv`) and was relaunched unchanged for levels 0.5 and 1.

## Sixth round: making the planner cheaper and finer (fixed on 17 Nov, before launching)

The robustness exam (experiment 11) left three measured weak points: each decision takes 495–520 ms (the limit is 500), with unknown dynamics collisions come back (3.8 %), and about 6 points of the result are manoeuvres with more than 5 segments. The new options are all off by default: the fifth-round planner does not change.

| Variant | Options | What it does |
|---|---|---|
| `lazy05`, `lazy10` | `lazy=0.05` / `0.1` | (lazy) If what is being done still ends well with **all** the imagined vehicles and with that margin, no other candidate is imagined. |
| `guard05`, `guard10` | `own=<distilled 64 network>:lazy=…` | (guard) The distilled network (experiment 12) drives; the planner only intervenes when the network's imagined manoeuvre does not end well. |
| `cautious` | `cautious=1` | (cautious) Each candidate is scored with its worst imagined vehicle, not with the mean. |
| `segments` | `segments=5` | A success with more than 5 segments is worth 0.5 less (still worth more than not arriving). |
| `segments_w` | `segments=5:w_switch=0.03` | In addition, each gear change subtracts 0.03: other things being equal, the shorter manoeuvre wins. |
| `bulb` | `segments=5:w_switch=0.03:begin=1` | (bulb) In addition, at the first decision, swinging out towards the opposite side (1.5, 2.5 or 3.5 s) is tried, followed by each of the best 8 policies. |

**Calibration:** the 400 scenarios of the training library (`selector_lib_v1.json`), with unmodelled dynamics at levels 0.5 and 1, student of repetition 0. Reference: the fifth round on those same scenarios.

**Selection rules** (with the mean of the two levels):
- **Cheaper** (`lazy`, `guard`): a variant qualifies if it completes at most 1 point less than the reference and collides no more than 0.5 points more. Among those that qualify, the one with the least time per decision.
- **Cautious:** adopted if it completes at most 1 point less than the reference.
- **Segments:** among `segments`, `segments_w` and `bulb`, the one that completes the most manoeuvres with 5 segments or fewer, provided the total does not drop by more than 1 point.

**Exam** (only of the chosen ones, on `eval_set_v2`: no perturbations, medium, maximum, and medium with noise and unknown dynamics). Criteria:
- **Cheaper:** same success as the fifth round (±1 point) with less than half the time per decision; for `guard`, less than 100 ms on average.
- **Cautious:** collisions with noise and unknown dynamics halved or better (currently 3.8 %) without losing more than 1 point.
- **Segments:** success with 5 segments or fewer goes up (currently 87.4 % with medium perturbations) without the total going down.

```bash
sbatch --array=0-8 --export=ALL,TASKS=cluster/tasks/calib2.txt cluster/task_batch.sbatch
```

### Self-supervised residual (17 Nov, fixed before the exam)

The filter only identifies the effects it knows. With `residual=1`, the internal simulator also adds what the filter's best vehicle does **not** explain about the motion. It is learned without labels, from the one-step prediction error during the episode itself (`VehicleFilter.residual`): a first-order kinematic correction with 7 coefficients (moving more or less than the wheels dictate, sliding sideways, drifting in a fixed direction, turning with the steering straight, turning more or less than expected, and always deviating to the same side). It is a Bayesian linear regression that starts from zero: with little data or a lot of noise, the correction stays close to zero. The prior widths were fixed in advance and have not been tuned to anything.

Check in open field (`tests/test_kinematic_residual.py`): with the vehicle moving 12 % more than the wheels dictate, the error when predicting 6 s in open loop drops from 0.39 m to 0.01 m; with all the held-out effects at once, from 0.55 m to 0.13 m; with none, the correction is zero.

- **Calibration** (library, levels 0.5 and 1): it must not spoil what already works. It qualifies if it completes at most 1 point less than the fifth round.
- **Exam** (`eval_set_v2`). Criterion: recover at least half of what is lost with unknown dynamics (currently 93.7 % → 90.2 %, and 89.1 % with noise as well) and bring collisions below 1 %.

```bash
sbatch --array=0-1 --export=ALL,TASKS=cluster/tasks/batch3.txt cluster/task_batch.sbatch
```

### Seventh round: putting together what has worked (fixed on 17 Nov, before launching)

From the sixth round and the residual, three things passed their rules: the lazy planner (same success in a third of the time), preferring short manoeuvres with a swing-out (+2 points with 5 segments or fewer) and the correction learned while driving (+3.3 points with noise and unknown dynamics). Here they are tested together:

- `seventh`: `lazy=0.05:segments=5:w_switch=0.03:begin=1:residual=1`, with the 70 policies.
- `septima35`: the same with 35 random policies (`sub=s1n35`), because with 35 the fifth round gave the same as with 70.

**Calibration** (library, levels 0.5 and 1): it qualifies if it completes at most 1 point less than the fifth round and collides no more than 0.5 points more.
**Exam** (`eval_set_v2`, the six conditions). Criterion for adopting it as the best model: lose no more than 1 point in any condition against the fifth round, gain with noise and unknown dynamics, and take less than half the time.

```bash
sbatch --array=0-3 --export=ALL,TASKS=cluster/tasks/seventh.txt cluster/task_batch.sbatch
```

**Result and decision (17 Nov).** The calibration was met (91.4 % against 90.9 % for the fifth round, no collisions, 251 ms). In the exam, mean of the six conditions, fifth → seventh: completed 92.0 % → 92.5 %; with 5 segments or fewer 85.6 % → 88.9 %; collisions 1.1 % → 0.7 %; time per decision 497 → 260 ms. Two of the three points of the criterion are met: it loses no more than 1 point in any condition (the worst, 0.9) and gains with noise and unknown dynamics (+2.0, p = 0.09); the time is at 52 % rather than below 50 %. `septima35` does not qualify (it loses 1.7 points without perturbations, p = 0.004).

**It is adopted as the best model**, by the author's decision and knowing that the time point is not fully met. Its full specification:

```
pool=all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E:model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:manoeuvres=reverse23:lazy=0.05:segments=5:w_switch=0.03:begin=1:residual=1
```

In `experiments/11_robustness/exam.sh` it is the model `seventh`; `best` is still the fifth round, so that earlier results can be reproduced. With a vehicle of a different speed, `horizon` (steps imagined) must be scaled: at half the speed, `horizon=600`.
