# 11 · Robustness exam

**Question.** The best model (experiment 10, fifth round) completes 95 / 92 / 87.5 % of the feasible manoeuvres. How much of that holds when the exam includes what it has so far left out?

The review of 17 November found that the exam did not cover:

| What was missing | How it is added here |
|---|---|
| **Left turns** | Half of the scenarios of the new exam carry `mirror`: the real world is the reflection (x → −x) of the simulated one. |
| **Sensor noise** | `--sensor-level 1`: noise in position (2 cm), heading (0.3°), speed (0.02 m/s) and steering (0.3°). The model no longer reads the exact state, only the measured one. |
| **Unknown dynamics** | `--held-out-level 1`: six effects that neither the training nor the filter know about (`src/headland_rl/envs/held_out.py`). |
| **Continuing down the alley** | `--alley-m 3`: after arriving, a simple tracker must drive 3 m into the alley without touching the rows. |
| **Limit of 5 segments** | The summary also gives the success counting only manoeuvres with 5 segments or fewer. |
| **Reused exam** | `data/eval/eval_set_v2.json`: 600 new scenarios (seed 2027), against the 300 of `eval_set_v1`. |

## How each piece works

- **Left turn.** The vehicle and the vineyard are symmetric, so a left turn is the reflection of a right one. The simulator still works in the usual frame; what switches sides are the signed effects of the held-out dynamics (off-centre wheels, shorter steering end stop on one side, drift direction). `tests/test_robustness.py` checks the symmetry of the dynamics and that those effects switch sides. **Consequence:** without held-out dynamics, a left turn gives exactly the same as its reflection; the difference can only appear with it. On the real vehicle, the reflection is applied to the measurements and to the steering command.
- **Held-out dynamics**, with their maxima (level 1; provisional decision, without measurements of the Twizy). Each effect is switched on with probability 1/2, as in the unmodelled dynamics.

  | Effect | Maximum |
  |---|---|
  | Off-centre wheels | ±2° |
  | Limited steering rate | between 60 and 25 °/s |
  | Shorter steering end stop on one side | 20 % |
  | The vehicle advances more than the wheels dictate | 15 % |
  | Downhill lateral drift, in any direction | 5 cm/s |
  | Random heading jolts (uneven ground) | 2 °/s |

- **Sensor noise.** White noise on each measurement. The Twizy carries a dual-antenna GNSS-RTK; the values are somewhat worse than the data sheet. The planner, the filter and the classical tracker now read `measured_state()`, not the true state.
- **Recalibrating the filter.** The filter compares each measurement with the previous one. With noise, it attributes to the vehicle what is the noise of two measurements. Correction: its tolerance goes from σ to √(σ² + 2·noise²), with the data-sheet noise (`sens=1` in the planner). There is nothing to tune by hand.
- **Continuing down the alley.** A look-ahead tracker (2 m) on the alley axis, at 0.5 m/s, with the same dynamics and the same sensors as the episode. It is not tuned to anything. The usual success does not change: this is a separate column (`success_row`).

## Protocol (fixed on 17 November, before testing)

- **Exam:** `eval_set_v2`, unmodelled dynamics of level 0.5 (the training one), `--alley-m 3`.
- **Conditions:** `base`, `sensors` (sensors, level 1), `held_out` (held-out, level 1) and `both` (both).
- **Models:**
  - the best model (`recovery_reverse`, with the student of repetition 0);
  - F_pert (repetition 0), as a reference for a single policy;
  - the classical solution with the mean vehicle.
- **Choice of `sens`:** on 48 scenarios of the training library, with level-1 noise. `sens=1` is used unless it completes fewer manoeuvres than `sens=0`.
- **Measurements:** feasible manoeuvres completed (as always), with 5 segments or fewer and continuing down the alley; collisions; and, with held-out dynamics, left turns versus right turns.
- **Criterion.** The result "holds" in a condition if the best model:
  - loses less than 5 points of completed manoeuvres with respect to `base` (scenario-by-scenario comparison, McNemar),
  - and stays above F_pert in that same condition.
- **Nothing tuned to the new exam.** If anything is changed after seeing these results, it is chosen with training scenarios and stated.

## Usage

```bash
bash experiments/11_robustness/exam.sh
```

```bash
uv run python experiments/11_robustness/analyse.py
```

On CESGA: `sbatch --array=0-3 cluster/robustness.sbatch` (one condition per task).

## Limits of this exam

- The magnitudes of the held-out dynamics and of the noise are provisional: there are no measurements of the Twizy.
- The noise is white. A real GNSS also has slow errors that last seconds.
- "Continuing down the alley" depends on the chosen tracker; with another controller the percentage would change.
- The simulator's side walls and the fixed-width vehicle remain as they were.

## Oblique alley end (17 Nov, fixed before measuring)

Until now all rows ended at the same height and the headland was a strip perpendicular to them. In a triangular or trapezoidal plot this is not so: the rows end staggered along an oblique line.

- **What has been added** (`CropParams.end_angle_deg`): the row whose centre is at x ends at y = x·tan(angle). The headland is the strip parallel to that line, and its width is measured perpendicularly (so an angle does not narrow it). The entry of the target alley lies on the line: further ahead than the exit with a positive angle, further back with a negative angle. With zero angle, the simulator is exactly the usual one (`tests/test_oblique_row_end.py`).
- **Who knows the angle.** The planner's internal simulator and the classical planner know it (it comes from the map). The policies do not: they receive the same 3 geometry numbers as always and have never seen a target that is not level with the exit.
- **What is measured, without retraining anything:** the 600 scenarios of the new exam with the alley end at ±10°, ±20° and ±30°, re-deciding with Hybrid A* which are feasible. Medium perturbations. Models: seventh and fifth round, F_pert, the distilled network and the classical solution.
- **What is expected:** that the planner holds up better than a single policy, as happened with other vehicle sizes, and that all lose more the larger the angle. It is a measurement, with no pass criterion: it serves to decide whether retraining with a varied angle is needed.

```bash
sbatch --array=0-5 --cpus-per-task=64 --mem=64G --export=ALL,TASKS=cluster/tasks/oblique_derive.txt cluster/task_batch.sbatch
sbatch --array=0-5 --export=ALL,TASKS=cluster/tasks/oblique_exam.txt cluster/task_batch.sbatch
```

```bash
uv run python experiments/11_robustness/oblique_figure.py
```

### Result (17 Nov)

Feasible manoeuvres completed (in brackets, scenarios with a collision). Medium perturbations.

| Alley end | Feasible | Seventh round | Fifth round | F_pert | Distilled network | Classical |
|---|---|---|---|---|---|---|
| −30° | 565 | 57.9 % (0 %) | 57.3 % (0 %) | 12.9 % (65 %) | 11.9 % (12 %) | 47.8 % (41 %) |
| −20° | 554 | 82.9 % (0 %) | 82.9 % (0 %) | 22.9 % (61 %) | 20.4 % (15 %) | 50.9 % (41 %) |
| −10° | 543 | 91.2 % (0 %) | 90.6 % (0 %) | 46.8 % (48 %) | 40.3 % (15 %) | 49.4 % (43 %) |
| 0° | 541 | 93.5 % (0.2 %) | 93.7 % (0 %) | 68.6 % (33 %) | 73.8 % (6 %) | 43.4 % (47 %) |
| +10° | 541 | 92.8 % (0 %) | 92.6 % (0 %) | 25.9 % (69 %) | 45.8 % (20 %) | 41.8 % (50 %) |
| +20° | 554 | 80.5 % (0 %) | 80.7 % (0 %) | 9.4 % (80 %) | 19.9 % (45 %) | 40.3 % (48 %) |
| +30° | 555 | 71.7 % (0.2 %) | 71.2 % (0 %) | 1.3 % (86 %) | 8.1 % (59 %) | 35.9 % (50 %) |

- **The expectation is met.** The planner holds up better than a single policy, and all those that do not know the angle lose more the larger it is.
- **Up to ±10° the planner loses 1–2 points** on the feasible scenarios in both exams (p = 0.05 and p = 0.36). With ±20° it loses 9–13 and with ±30°, 22–33.
- **It does not collide** (1 collision in 3,568 episodes): what it cannot solve it leaves stopped or half done.
- **The main policy alone** would finish, according to the internal simulator, 61 % with 0°, 20–49 % with ±10° and 0–12 % with ±30°. The rest is contributed by the planner chaining policies.
- **The classical solution does not notice the angle** because it plans with the real map. With −30° it solves 86 of the planner's 238 failures, and with +30°, 44 of 157.
- **Decision:** the current model is valid up to about 10°. Beyond that, policies must be trained with a varied angle: experiment 13 (`experiments/13_oblique/`).
