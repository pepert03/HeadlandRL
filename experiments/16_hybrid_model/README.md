# Experiment 16 · Hybrid world model (line 1)

**Question:** can the vehicle learn by itself, without labels, the part of its motion that the hand-written model does not explain, know how far to trust what it imagines, and with that complete more manoeuvres and collide less when the dynamics are not as expected?

**Where it comes from.** It is line 1 of the review of 25 November (`docs/reporting.md`). The best model imagines with a hand-written simulator. The only thing learned without labels that adds manoeuvres is a linear correction fitted while driving (+3.3 points in the hardest condition, 17 November). With unknown dynamics it loses 2–3 points and goes from colliding in 0.2 % of the scenarios to 1–2 %; with twice the unknown dynamics, the fifth round dropped to 82.6 % and collided in 8 %.

**Status (26 Nov 2026):** part A (the ceiling) done: there is only room with unknown dynamics ×1.5 and ×2, and it is mostly in collisions. Part B done, with a negative result: none of the variants meets the fixed criterion. The learned basis reduces collisions with dynamics ×1.5 (from 3.7 % to 1.7 %) but does not complete more manoeuvres and loses 2.4 points with sensor noise; giving uncertainty to the correction makes the planner too cautious. The exam has not been touched. Part D (position uncertainty): done, with a negative result; imagining with 3 cm of position error or compensating the delay does not reduce collisions with GPS errors. Parts C and D not started.

## What the best model imagines today

- **Hand-written physics** (`BatchSim`): bicycle model, first-order actuators, gear change and full footprint.
- **A particle filter** that identifies 10 vehicle numbers with equations it already knows (4 of the vehicle, 5 effects and the delay).
- **A 7-coefficient linear correction** fitted in each episode to the one-step prediction error (`VehicleFilter.residual`). It only corrects displacement and yaw, not how the steering and speed respond.
- **5 imagined vehicles** (the most likely one and 4 filter samples), and each candidate's score is the mean.
- **What it lacks:** nothing learned before driving, no measure of how far to trust the correction or the noise, and no idea that its position may be wrong.

## Plan

| Part | What | Trains anything |
|---|---|---|
| **A. The ceiling** | How much the planner would gain with a perfect internal model | No |
| **B. The hybrid model** | The physics plus a small network that predicts what the physics does not explain, from the recent history, and gives its uncertainty. Trained without labels (predicting the next state) and measured by predicting dynamics it has not seen | Yes |
| **C. Inside the planner** | Imagining with the hybrid model instead of the filter and the linear correction. Chosen with the development set and confirmed once on an exam | No |
| **D. Position uncertainty** | Making the planner leave more margin when it knows less (GPS errors, part C1 of experiment 14) | To be decided |

The criteria of each part are fixed before launching it. Those of part A are below; those of B–D will be fixed when it is known how much room there is.

## Part A · The ceiling (fixed on 26 Nov 2026, before launching)

**What it is.** With `ceiling=1`, the planner imagines with the true vehicle and all its dynamics: the unmodelled ones and also the reserved ones, which nobody knows. It does not use the learned correction. If there are heading jolts, which are random, it imagines them 5 times. Everything else is the eighth round: same policies, same sensors (with noise, imagination starts from the measured state) and the filter still gives the vehicle to the policies.

- **Set:** `data/eval/dev_set_v2.json` (537 feasible out of 600). The exam is not touched.
- **Conditions:** `base`, `held_out` (unknown dynamics ×1), `held_out15` (×1.5), `held_out2` (×2) and `both` (×1 with sensor noise).
- **Models:** `round8` and `round8` with `ceiling=1`.
- **Measures:** feasible manoeuvres completed and scenarios with a collision, compared scenario by scenario (exact McNemar).
- **"There is room" in a condition:** the ceiling gains at least **1.5 points** with p < 0.05, or collides in fewer scenarios with p < 0.05.
- **How to read it:**
  - Room in `held_out` or in `both`: the goal of parts B and C is to recover at least half of it in those conditions.
  - Room only with ×1.5 or ×2: line 1 is measured as robustness to stronger dynamics, and reported as such.
  - No room in any: in this simulator the dynamics model is not the limiting factor. Line 1 is redirected to part D or work moves to line 2.
- **What the ceiling does not say:**
  - It is a perfect model of the unknown dynamics that we wrote ourselves. It says nothing about the real vehicle.
  - The policies still receive the vehicle from the filter and have not been retrained.
  - With sensor noise, the starting position is still the measured one.
- **Checked with tests** (`tests/test_rollout.py`): `BatchSim` with the reserved dynamics reproduces the environment step by step, and what the planner imagines with `ceiling=1` is what happens.

### Result (26 Nov; `analyse_ceiling.py`)

Development set, 537 feasible out of 600. Feasible manoeuvres completed and, in brackets, scenarios with a collision:

| Condition | `round8` | `ceiling` | Difference | Only the ceiling succeeds / only the eighth (p) | Only the ceiling collides / only the eighth (p) | Room |
|---|---|---|---|---|---|---|
| `base` | 93.1 % (0.3 %) | 94.0 % (0.0 %) | +0.9 | 12 / 7 (0.36) | 0 / 2 (0.5) | no |
| `held_out` (×1) | 91.4 % (1.2 %) | 92.6 % (0.2 %) | +1.1 | 18 / 12 (0.36) | 1 / 7 (0.07) | no |
| `held_out15` (×1.5) | 88.1 % (3.7 %) | 91.1 % (0.2 %) | **+3.0** | 29 / 13 (0.02) | 1 / 22 (< 0.0001) | **yes** |
| `held_out2` (×2) | 83.1 % (4.8 %) | 88.5 % (0.7 %) | **+5.4** | 35 / 6 (< 0.0001) | 3 / 28 (< 0.0001) | **yes** |
| `both` (×1 and noise) | 91.4 % (1.8 %) | 92.6 % (0.8 %) | +1.1 | 19 / 13 (0.38) | 3 / 9 (0.15) | no |

- **Criterion: there is only room with stronger unknown dynamics.** From here on line 1 is measured as robustness to ×1.5 and ×2.
- **With the usual unknown dynamics (×1), today's model is close to the ceiling:** a perfect model would give 1.1 points (not significant) and would bring collisions down from 7 scenarios to 1 (p = 0.07).
- **With ×1.5 and ×2 the room is mostly in safety:** from colliding in 3.7 % and 4.8 % of the scenarios to 0.2 % and 0.7 %, and 3.0 and 5.4 more points of manoeuvres.
- **Not even a perfect model recovers everything:** with ×2 the ceiling completes 88.5 %, 5.5 points less than with medium perturbations. That is no longer the model: the policies do not know how to perform the manoeuvre with those dynamics.
- **Goal for parts B and C** (half the room): with ×2, at least 2.7 more points and no more than 2.7 % of scenarios with a collision; with ×1.5, at least 1.5 more points and no more than 2.0 %. Without losing with ×1 or with `base`.
- **Check that everything is reproducible:** the eighth round gives exactly the same in `base` and `both` as in experiment 15 (93.1 % and 91.4 %).
- **In the 4- or 5-segment manoeuvres** (59 scenarios) the ceiling completes between 5 and 7 more points in every condition (for example 66.1 % against 61.0 % in `base`); with 59 scenarios this cannot be distinguished from chance.

### Where the room comes from (26 Nov; `by_effect.py`, descriptive)

The reserved dynamics of each scenario come from its seed, so which effects each one had active is known without running anything. With ×2, how much the eighth round changes when each effect is active (with the others fixed, in points):

| Effect | Today's correction covers it | Complete | Collide |
|---|---|---|---|
| Shorter steering stop on one side | no | **−12.1** | +2.8 |
| Rate-limited steering | no | **−7.8** | +1.6 |
| Heading jolts | no (random) | −5.0 | +1.9 |
| Misaligned wheels | yes | −0.8 | −0.4 |
| Lateral drift | yes | +1.8 | −1.3 |
| Moves further than the wheels indicate | yes | +2.7 | **+7.0** |

- **What costs manoeuvres is what today's correction cannot describe:** how the steering responds (stop and rate).
- **What causes collisions is moving too far,** which the correction does describe: it collides in 8.4 % of the scenarios with that effect and in 1.3 % without it. The correction takes 2 s to kick in and starts from "there is no error"; meanwhile the planner imagines with full confidence.
- Hence the two pieces of part B: imagination that reflects what is not yet known, and a correction that also reaches the steering and the speed.

## Part B · The hybrid model (fixed on 26 Nov 2026, before launching each variant)

Each variant is the eighth round with one more piece:

| Variant | What it adds | Trains anything |
|---|---|---|
| `inc` | **Uncertainty of today's correction.** Each imagined vehicle (except the first) carries a sample of the 7 coefficients instead of their mean; before there is data, a sample from the prior (`res_samples=1`) | No |
| `hib` | **Correction with a learned basis.** A small network, trained before driving and without labels on randomly generated perturbations (different from the reserved ones), provides the functions on which the coefficients are fitted while driving. It also corrects the response of the steering and the speed | Yes |
| `hib_inc` | Both | Yes |

**Selection with the development set** (`dev_set_v2`, 5 conditions):

- **Goal (half the room):** with `held_out2`, at least 2.7 more points than the eighth round and at most 2.7 % of scenarios with a collision; with `held_out15`, at least 1.5 more points and at most 2.0 %.
- **Do not spoil the normal case:** in `base`, `held_out` and `both`, lose no more than 1 point and do not collide in more scenarios with p < 0.05.
- **Proceeds to the exam:** the variant that meets the goal in `held_out2` or in `held_out15` without spoiling the normal case. If several do, the one with the most manoeuvres completed on average between the two; within 0.5 points, the simplest (`inc`, `hib`, `hib_inc`, in that order).
- **Half victory:** if it only meets the collision part in both conditions without losing more than 1 point of manoeuvres, it is reported as "recovers safety" and proceeds anyway.
- **If none meets it:** negative result, without touching the exam.

**Confirmation on the exam** (`eval_set_v3`, 1,200 scenarios; not used for this question), once only and only the chosen one, against the eighth round:

- **Met** if with `held_out2` or `held_out15` it gains at least 1.5 points with p < 0.05 or collides in fewer scenarios with p < 0.05 (exact McNemar).
- **And does not spoil the normal case:** in `base`, `held_out` and `both` it loses no more than 1 point, and the 95 % upper bound of the collision difference is below 1 point (as in the replication of experiment 15).

### Result of `inc` (26 Nov; `analyse_ceiling.py --model inc`): not met

Development set, 537 feasible out of 600:

| Condition | `round8` | `inc` | Difference (p) | Collisions, `round8` → `inc` | 4 or 5 segments, `inc` against `round8` |
|---|---|---|---|---|---|
| `base` | 93.1 % | 92.6 % | −0.6 (0.58) | 0.3 → 0.3 % | 59.3 % against 61.0 % |
| `held_out` (×1) | 91.4 % | 88.8 % | **−2.6 (0.009)** | 1.2 → 1.3 % | 45.8 % against 61.0 % |
| `held_out15` (×1.5) | 88.1 % | 85.8 % | −2.2 (0.07) | 3.7 → 2.8 % | 40.7 % against 54.2 % |
| `held_out2` (×2) | 83.1 % | 82.5 % | −0.6 (0.77) | 4.8 → 3.3 % | 40.7 % against 44.1 % |
| `both` (×1 and noise) | 91.4 % | 88.1 % | **−3.4 (0.0005)** | 1.8 → 1.3 % | 44.1 % against 62.7 % |

- **It does not meet the goal:** with ×1.5 and ×2 it does not complete more, and collisions drop somewhat (9 scenarios against 14 and 9 against 18, not significant) but not to the 2.0 % and 2.7 % required.
- **It spoils the normal case:** it loses 2.6 and 3.4 points with the usual unknown dynamics, almost all in 4- or 5-segment manoeuvres (46 % against 61 %).
- **Why:** the imagined vehicles stop agreeing. The priors of the correction were set by hand on 17 November (for example, 15 % advance error per metre) and are wide for what actually happens with ×1. In a long manoeuvre the five vehicles almost never all end well, and the planner prefers to stop. It is the same pattern as scoring with the worst case (17 November).
- **What is learned:** uncertainty only helps if it has the right size. Set by eye, it makes the planner timid.

### Result of `hib` (26 Nov): not met, and it uncovers an implementation bug

Development set, 537 feasible out of 600:

| Condition | `round8` | `hib` | Difference (p) | Collisions, `round8` → `hib` | Only `hib` collides / only `round8` (p) |
|---|---|---|---|---|---|
| `base` | 93.1 % | 93.1 % | 0.0 (1) | 0.3 → 0.5 % | 1 / 0 (1) |
| `held_out` (×1) | 91.4 % | 90.9 % | −0.6 (0.61) | 1.2 → 1.0 % | 1 / 2 (1) |
| `held_out15` (×1.5) | 88.1 % | 88.1 % | 0.0 (1) | **3.7 → 1.7 %** | 0 / 12 (0.0005) |
| `held_out2` (×2) | 83.1 % | 84.2 % | +1.1 (0.26) | 4.8 → 3.3 % | 6 / 15 (0.08) |
| `both` (×1 and noise) | 91.4 % | 83.4 % | **−8.0 (< 0.0001)** | 1.8 → 1.7 % | 7 / 8 (1) |

- **Not met:** with ×1.5 it brings collisions down to less than half (meeting that part of the goal), but does not complete more; with ×2 it stays at +1.1 points and 3.3 % collisions (2.7 points and 2.7 % were required).
- **With sensor noise it loses 8 points.** Cause, found afterwards: the new regression used the noise-free tolerance, whereas today's correction uses the filter's, which widens with the declared sensor noise. With noise, the new regression was fitting the noise. "Without the network it is exactly today's correction" had only been checked without noise.
- **Fixed:** `Base.posterior(..., var_extra=noise_variance(pf))`, with a test that fails without the fix (`tests/test_hybrid_model.py`). The fixed variants are called `hibc` and `hibc_inc`; the results of `hib` and `hib_inc` are kept as they are.

### How the basis predicts what it has not seen (26 Nov; `predict.py`)

Reserved dynamics ×2, with vehicles generated separately (neither exam nor development set). Root-mean-square error when predicting the one-step residual:

| Steps seen | Residual | No correction | Today's correction | Learned basis |
|---|---|---|---|---|
| 20 | Displacement | 6.7 mm | 1.4 mm | 1.4 mm |
| 20 | Yaw | 0.0039 rad | 0.0027 rad | 0.0027 rad |
| 20 | Steering response | 0.011 rad | not corrected | **0.0056 rad** |
| 80 | Displacement | 5.4 mm | 0.19 mm | 0.19 mm |
| 80 | Yaw | 0.0029 rad | 0.0023 rad | 0.0023 rad |
| 80 | Steering response | 0.026 rad | not corrected | **0.016 rad** |

- **The new part (the steering) transfers to effects it has not seen:** half the error with 20 steps and 39 % less with 80.
- **In displacement and yaw the network adds nothing** to the hand-written functions, neither here nor in the training family (1.74 mm against 1.74 mm with 20 steps seen).
- **Suspicion about the training:** the loss barely went down (from −18.5 to −19.5). The tolerance of each regression could not go below the filter's (6 mm per step) and the residuals are 2–4 mm, so fitting better was hardly rewarded.

### Second batch (fixed on 26 Nov, before launching): fix the bug and retrain without the floor

| Variant | What changes relative to `hib` |
|---|---|
| `hibc` | The sensor-noise fix. Same basis |
| `hibc_inc` | The same, with samples of the coefficients |
| `hib2` | Also, the basis is retrained without the tolerance floor (`--free-sigma`). While driving the filter's tolerance is still used |

Same data, same development set and same part B criterion. The exam is still untouched.

### Result of the second batch and part B verdict (26 Nov): no variant meets it

Development set, 537 feasible out of 600. Difference in manoeuvres completed against the eighth round and, in brackets, scenarios with a collision:

| Condition | `round8` | `hibc` | `hib2` | `hibc_inc` | `ceiling` (part A) |
|---|---|---|---|---|---|
| `base` | 93.1 % (0.3 %) | 0.0 (0.5 %) | 0.0 (0.5 %) | −5.6 (0.3 %) | +0.9 (0.0 %) |
| `held_out` (×1) | 91.4 % (1.2 %) | −0.6 (1.0 %) | −0.4 (0.8 %) | −5.4 (0.7 %) | +1.1 (0.2 %) |
| `held_out15` (×1.5) | 88.1 % (3.7 %) | 0.0 (**1.7 %**) | 0.0 (2.5 %) | −5.4 (1.3 %) | +3.0 (0.2 %) |
| `held_out2` (×2) | 83.1 % (4.8 %) | +1.1 (3.3 %) | +1.1 (3.3 %) | −3.7 (2.5 %) | +5.4 (0.7 %) |
| `both` (×1 and noise) | 91.4 % (1.8 %) | **−2.4** (1.7 %) | −3.4 (2.3 %) | −10.1 (1.3 %) | +1.1 (0.8 %) |

- **`hibc`** (the basis, with the noise bug fixed): does not complete more with ×1.5 or ×2 (goal: 1.5 and 2.7 points). In collisions it meets the goal with ×1.5 (1.7 %; 0 new scenarios and 12 fewer, p = 0.0005) and not with ×2 (3.3 %; 6 / 15, p = 0.08). **And it spoils `both`:** it loses 2.4 points (7 / 20, p = 0.02). Fixing the bug recovered 5.6 of the 8 points lost, not all of them.
- **`hib2`** (retrained without the tolerance floor): the same or worse. The floor was not the limit: the learned tolerance drops to 1 mm per step, but when predicting the reserved dynamics it performs like the first one (steering: 0.0056 rad with 20 steps seen and 0.016 with 80).
- **`hibc_inc`** (with samples of the coefficients; `hib_inc` gives the same): it collides least (1.3 % and 2.5 %, within the goal), but loses between 4 and 10 points in every condition. The "half victory" required not losing more than 1.
- **Verdict: none meets it. The exam is not touched** and the eighth round remains the best model.
- **What has been seen:**
  - The learned basis predicts the steering response to effects it has not seen with half the error, and that translates into fewer collisions with strong dynamics (from 22 scenarios to 10 with ×1.5), without losing manoeuvres when there is no sensor noise.
  - It does not translate into more manoeuvres completed. The ceiling already said that the perfect model only gives 3 and 5.4 points; the basis still has error exactly where it matters most (0.016 rad with the steering at the stop).
  - Giving uncertainty to the correction reduces collisions, but makes the planner too cautious, both with the hand-set priors and with the learned ones.
- **What remains unresolved:**
  - Why `hibc` loses 2.4 points with sensor noise. Untested hypothesis: with noise, the 24 extra functions of the position regression fit part of the noise even though the tolerance is correct.
  - It has not been separated how much of the steering improvement comes from the network and how much from the 7 linear terms that accompany it.
  - The training family has no "stop"-type effect. Adding one would bring training closer to what the exam reserves.

### The learned basis (`hib`): how it is built

- **`base.py`**: the five residuals of each step (response of speed and steering; longitudinal, lateral displacement and yaw) as a linear combination of the 7 hand-written functions plus those given by two small networks (one for the actuators and another for the motion, 12 functions each). The coefficients are fitted while driving with the same Bayesian regression as today. Without the network it is exactly today's correction (`tests/test_hybrid_model.py`).
- **`family.py`**: the family of training perturbations, randomly generated, and the data generator. It does not contain the reserved effects as written in the exam.
- **`train_basis.py`**: trains the networks without labels. For each perturbed vehicle, it fits with the first n steps and is asked to predict the next 40 with their uncertainty. It also learns the prior precision of its coefficients and the tolerance of each regression.
- **In the planner:** `base=<npz>` (experiment 10). Each imagined vehicle carries its coefficients; with `res_samples=1`, samples instead of the mean.

## Part D · Position uncertainty (fixed on 26 Nov 2026, before launching)

**Where it comes from.** With persistent GPS errors (part C1 of experiment 14: a 3 cm bias lasting about 20 s, 10 cm jumps and 0.1 s of pose delay), the eighth round collides in 2.8 % of the scenarios of `eval_set_v2`, and in 5.2 % if there are also unknown dynamics.

**Diagnosis** (with those results, without running anything):

- It collides late and close to the goal: at a median of 20–22 s and about 2 m away, when entering the target alley.
- Almost always against a row or the side boundary (15 of 17, 27 of 31 and 45 of 47 depending on the condition).
- In narrow alleys: 2.2–2.5 m on average against 2.8 m.
- They are scenarios that without GPS errors were completed passing 4–14 cm from the rows (the norm is 30 cm).
- The planner takes its position as exact: a plan that passes at 4 cm scores as safe.

**Variants** (the eighth round with one more option; what is declared is always the nominal magnitude, as is done with sensor noise):

| Variant | Option | What it does |
|---|---|---|
| `pos` | `gps_pos=1` | The imagined vehicles (except the first) start from positions shifted by a standard error of 3 cm, in opposite pairs and new at each decision. The imagined policies see the measured position; collisions are checked with the shifted one |
| `ret` | `gps_ret=1` | Before imagining, it advances the measured pose by the 0.1 s it arrives late, with the measured speed and steering |
| `pos_ret` | both | |

**Selection with the development set** (`dev_set_v2`):

- **Conditions:** `gps`, `gps_both` and `gps2` (twice the real error with the same declared). And `sensors` with the error declared but absent, only for `pos`: it measures the cost of declaring an error that does not exist. Not tested with `ret`: a system's delay is measured once.
- **"Collides less":** with `gps` and `gps_both` together, fewer scenarios with a collision than the eighth round with p < 0.05 (exact McNemar).
- **"Does not lose manoeuvres":** in those two conditions together, at most 1 point fewer manoeuvres completed.
- **"Does not spoil"** (variants with `pos`): in `sensors`, at most 1 point less and no more collisions with p < 0.05.
- **Proceeds to the exam:** the variant that meets all three. If several do, the one that removes the most collisions; if tied, the simplest.
- **If none meets it:** negative result, without touching the exam.
- **Also reported:** the part C1 line (colliding in less than 2 % of the scenarios), which with 600 scenarios is 12 and does not decide by itself.

**Confirmation on the exam** (`eval_set_v3`, 1,200 scenarios; not used with GPS errors), once only and only the chosen one, against the eighth round:

- **Met** if with `gps` and `gps_both` together it collides in fewer scenarios with p < 0.05 and loses no more than 1 point of manoeuvres, and in `sensors` it loses no more than 1 point and the 95 % upper bound of the collision difference is below 1 point.
- **If met,** it becomes the best model when there is a declared localisation error.

### Result of part D (26 Nov; `analyse_gps.py`): no variant meets it

Development set, 537 feasible out of 600. Manoeuvres completed and, in brackets, scenarios with a collision:

| Condition | `round8` | `ret` | `pos` | `pos_ret` |
|---|---|---|---|---|
| `gps` | 89.2 % (3.8 %) | 89.4 % (3.8 %) | 89.6 % (3.7 %) | 89.6 % (3.0 %) |
| `gps_both` | 88.1 % (3.8 %) | 88.6 % (3.5 %) | 88.8 % (3.3 %) | 87.7 % (3.5 %) |
| `gps2` (real error ×2) | 82.5 % (8.5 %) | 80.4 % (9.8 %) | 84.0 % (8.2 %) | 83.1 % (8.8 %) |
| `sensors` (declared and absent) | 92.0 % (1.0 %) | – | 91.8 % (1.0 %) | – |

With `gps` and `gps_both` together, scenarios where only the variant collides / only the eighth round: `ret` 13 / 15 (p = 0.85), `pos` 16 / 20 (p = 0.62), `pos_ret` 17 / 24 (p = 0.35).

- **"Collides less": none.** The differences are within chance.
- **They do not lose manoeuvres or spoil anything** when the declared error does not exist (`sensors`: −0.2 points and the same collisions).
- **Verdict: negative result. The exam is not touched.**
- **The collisions move a lot between scenarios** from one variant to another (16 new and 20 fewer with `pos`) without the total changing: with GPS errors, whether it collides depends on details.

### Why it does not work (26 Nov; `gps_error.py`, descriptive)

The GPS error of each episode comes from its seed, so it can be reconstructed step by step without running anything. Eighth round, development set, last 3 s of each episode:

| Condition | Collisions | Episodes with a GPS jump | Collisions among those with a jump | Collisions among those without | Final bias: collisions / the rest |
|---|---|---|---|---|---|
| `gps` | 23 | 51 (8 %) | 2 of 51 (3.9 %) | 21 of 549 (3.8 %) | 5.2 / 3.7 cm |
| `gps_both` | 23 | 58 (10 %) | 2 of 58 (3.4 %) | 21 of 542 (3.9 %) | 5.1 / 3.6 cm |
| `gps2` | 51 | 51 (8 %) | 7 of 51 (13.7 %) | 44 of 549 (8.0 %) | 8.5 / 7.0 cm |

- **It is not the jumps.** That was my suspicion on seeing the result, and the data rule it out: at the normal magnitude it collides just as often with a jump as without. With twice the error the jumps weigh somewhat more, but 44 of the 51 collisions happen without any.
- **It is the slow bias, which is exactly what was declared:** it collides when the bias is somewhat larger than usual (5 cm against a median of 3.7 cm).
- **So why imagining with that error does not help.** In a narrow alley there is no plan with more clearance: the shifted imagined vehicles only serve to choose between plans, and there is no better one there. The variant neither stops more nor finds wider plans; that is also why it does not lose manoeuvres.
- **What would be needed** (untested): perceiving the rows, which the model does not see today, or giving up on alleys too narrow for the localisation error, trading collisions for unfinished manoeuvres.

## Usage

```bash
# part A (CESGA): round8 and ceiling in 5 conditions with the development set, about 10 minutes each
sbatch --job-name=ceiling16 --array=0-9 --export=ALL,TASKS=cluster/tasks/ceiling16_dev.txt cluster/task_batch.sbatch
uv run python experiments/16_hybrid_model/analyse_ceiling.py
uv run python experiments/16_hybrid_model/by_effect.py              # which effects explain the room (runs nothing)

# part B, variant inc: 5 conditions with the development set
sbatch --job-name=hib16 --array=0-4 --export=ALL,TASKS=cluster/tasks/hyb16_inc.txt cluster/task_batch.sbatch
uv run python experiments/16_hybrid_model/analyse_ceiling.py --model inc

# part B, learned basis: generate data, train and evaluate hib with the development set
J=$(sbatch --parsable --job-name=hib16_ent --array=0 --export=ALL,TASKS=cluster/tasks/hyb16_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=hyb16_hyb --array=0-4 --export=ALL,TASKS=cluster/tasks/hyb16_hyb.txt cluster/task_batch.sbatch
uv run python experiments/16_hybrid_model/analyse_ceiling.py --model hib

# part D: the eighth round and the three variants with GPS errors, with the development set
sbatch --job-name=gps16 --array=0-13 --export=ALL,TASKS=cluster/tasks/gps16_dev.txt cluster/task_batch.sbatch
uv run python experiments/16_hybrid_model/analyse_gps.py
```

Results are stored in `runs/model16/<model>/<condition>/exam_dev_set_v2/`.
