# Experiment 35 · Recalibrating the crash warning in a new physics

**Question:** on the slope, the stopping rule of experiment 33 abandons manoeuvres the model knows how to do. Is it enough to recalibrate its crash warning with a few minutes of driving recorded in that physics, to recover those manoeuvres without breaking anything where the rule already worked?

**Background.** From experiment 34. Requested on 9 Dec 2026 with "Yes, prepare it", in answer to "Shall I prepare an experiment to recalibrate the stopping rule in a new physics?".

## What is known before starting (all on `dev_set_v2`)

- **The model:** `ss10_r`, the three world models of experiment 31 with the rule of experiment 33. The rule stops in two cases:
  - by the score the models imagine: it does not set off if it is below −12, it abandons if it drops below −42;
  - by the crash warning: if **2 of the 3 models** imagine that the command ends in a crash for **2 consecutive decisions**.
- **On the slope the rule costs 8.6 points.** Without it, `ss10` completes 90.9 % of the feasible manoeuvres; with it, 82.3 %. In the field it costs 1.5 points (94.8 against 93.3 %).
- **What fires is the crash warning.** In 61 of the 64 abandonments of feasible manoeuvres on the slope it is 2 models imagining a crash for 2 consecutive decisions. The models imagine a crash in 0.9 % of the decisions on the slope and in 0.3–0.5 % in the field. The score hardly drops (median 25.5 against 29.9).
- **Two of every three of those warnings are false.** Of the 64 abandonments, without the rule 44 would have been completed and 14 would have crashed.
- **The rule works where it was chosen.** In the infeasible manoeuvres on the slope, with the rule it crashes in 12.7 %; without it, in 39.7 %.
- **Fine-tuning the model with logs (experiment 34) does not fix it.** It only improved on the slope because the warning fired less, and then it crashed more in the field.

## What is built (fixed on 9 Dec 2026, before launching)

**The idea.** On arriving at a new terrain, the vehicle performs a few calibration manoeuvres. In them the rule does not act, but what it would have warned is noted. With that, how many models have to imagine a crash (m, from 1 to 3) and for how many consecutive decisions (k, from 1 to 8) is tuned, or the warning is removed. The score (−12 and −42) is not touched. On a real vehicle, those manoeuvres would be done with a person ready to stop.

**The traces.** `ss10` without a rule drives 180 minutes in each physics, in scenarios from the training library (not from the exam), with nominal sensor noise. The score and the warning of each decision are recorded, and how each episode ends (`record.py` from experiment 34, now with `trace=1`). There are five physics:

| Physics | What for |
|---|---|
| `field` (usual terrain, levels 1 to 2) | the reference, and to check that it does not break anything |
| `mjl` (slope) | where the rule drops |
| `mjlr` (slope with faulty actuators) | **the held-out one:** never examined with any model |
| `mjb` (mud), `mjr` (actuators) | to check that it does not break anything where the rule already worked |

**Two ways of recalibrating** (`calibrate.py`, on the first 30 or 180 minutes of traces of that physics):

| Variant | What it uses | Which rule it chooses |
|---|---|---|
| `r1` (with outcomes) | whether each calibration manoeuvre was completed or crashed | the one that would have avoided most crashes without losing more completed manoeuvres, proportionally, than the current rule in the field |
| `r2` (without outcomes) | only what the models imagine | the one that would have stopped most often without stopping more, as a proportion of episodes, than the current rule in the field |

- **Ties:** in `r1`, the one losing least and then the one stopping most; in `r2`, the one requiring more models and more consecutive decisions. If not even the score alone fits within the field figure, the one losing least (`r1`) or stopping least (`r2`).
- **The field reference** is always measured with the 180 minutes of field traces, the current rule (2, 2) and the same program.
- **"Avoided" is optimistic:** a crash before which the rule would have stopped counts as avoided, as in experiment 33.
- This yields 20 rules: 4 variants (`r1_30`, `r1_180`, `r2_30`, `r2_180`) × 5 physics. Each one is examined in its physics.

**Exams** on `dev_set_v2`, all driven:

- **With recalibrated rule:** `c35_<variant>` in each physics, without noise and with noise. In the field: `mj1`, `mj2` and `mj1s`.
- **References in the held-out physics:** `ss10_r`, `cp10_v4a` and `round8` on `mjlr` and `mjlrs`.
- **Without stopping rule:** `nostop_ss10` in all physics.

## Rules (fixed on 9 Dec 2026, before launching)

- **The usual criteria**, scenario by scenario (exact McNemar), against `ss10_r` with the rule not recalibrated:
  - **beats:** completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05;
  - **falls short:** completes fewer with p < 0.05;
  - **replaces:** does not "fall short", is not more than 2 points below and does not crash more with p < 0.05.
- **Blocks:** each physics, without noise and with noise. In the field, as always: `mj1` + `mj2`, and `mj1s`.
- **A variant "works" if it meets all three:**
  1. **on the slope it improves:** beats in one block, and in the other neither "falls short" nor crashes more with p < 0.05;
  2. **in the held-out physics it does not get worse:** in neither of the two blocks does it "fall short" or crash more with p < 0.05;
  3. **it does not break anything:** it replaces `ss10_r` in both blocks of field, mud and actuators.
- **Q1 (deciding) · Does any variant work?**
- **Q2 · Is it necessary to know how the calibration manoeuvres ended?** `r2` against `r1`: if `r2_30` works, no.
- **Q3 · Are 30 minutes enough?** The 30 variants against the 180 ones.
- **Candidate:** among those that work, the one completing most manoeuvres on the slope, summing both blocks. If two are within half a point, the one with fewer minutes; if they tie, `r2`.
- **Confirmation:** once only, on `eval_set_v12` (seed 2039, built in experiment 34 and unused), on slope, held-out physics and field, with the rules calibrated on the traces (it is not recalibrated with the exam). **The same decides:** that it meets 1, 2 and, in the field, 3. It is reported against `nostop_ss10`, `cp10_v4a` and `round8`.
- **Also reported:**
  - which rule each variant chooses in each physics, and what it would have done with the traces;
  - crashes in the infeasible manoeuvres, against `ss10_r` and against `nostop_ss10`;
  - how many abandonments are due to the score and how many to the warning.
- **If none works,** the conclusion is that recalibrating the warning with traces like these is not enough, and which of the three conditions fails is stated. `eval_set_v12` is not touched. **There are no further batches.**
- **Adoption:** no model is adopted with this experiment. `round8` remains the adopted one.

**Prediction, written beforehand:**

- On the slope, `r1` will loosen the warning (more consecutive decisions, or all 3 models). It will recover between half and two thirds of the 8.6 points, and it will crash more in the infeasible ones than `ss10_r`.
- In field, mud and actuators, `r1` will leave the rule almost the same.
- `r2` will loosen more, because on the slope there are also more real crashes, and will end up close to having no rule.
- With 30 minutes (about 80 episodes, with 3 or 4 crashes) the choice of `r1` will be noisy.
- Q1: somewhat more likely yes than no.

## Caveats (written before launching)

- **The slope has already been looked at:** the diagnosis of experiment 34 is what motivates this one. That is why the held-out physics (`mjlr`) enters the deciding condition.
- **The calibration manoeuvres are driven without a rule.** A real vehicle would need someone ready to stop, or risk-free manoeuvres.
- **`r1` uses whether the manoeuvre was completed or crashed.** It is not a label of the vehicle or the terrain, but it is an outcome. `r2` uses none of that.
- **The traces are from library scenarios,** all feasible: there are no infeasible manoeuvres to calibrate with. The protection in infeasible ones can only be seen in the exam.
- **"Avoided" is optimistic:** while braking it may still crash (in experiment 33, 34 of 304 stops crashed while braking).
- **The comparisons involve few scenarios:** 63 infeasible on `dev_set_v2`.
- **Only the warning is recalibrated,** not the score: on the slope the score hardly stops anything.
- **I defined the physics myself,** everything is still MuJoCo and the noise is white.
- **`dev_set_v2` is heavily used** with these models.
- **Cost:** 5 recordings of 180 minutes of driving (minutes of CESGA time each), 20 exams with recalibrated rule (about 5 minutes each) and the references (`round8`, about 20 minutes per condition). Nothing is trained.

## Result (9 Dec 2026)

**The traces** (180 minutes without a rule in each physics, about 460 episodes):

| Physics | Completes | Crashes | The current rule would have stopped | Would have lost (completed) |
|---|---|---|---|---|
| Field | 96.2 % | 1.5 % | 3.4 % | 1.8 % |
| Slope | 92.8 % | 3.9 % | 10.5 % | 7.5 % |
| Held-out | 90.8 % | 5.3 % | 14.8 % | 10.3 % |
| Mud | 97.7 % | 1.4 % | 3.2 % | 2.0 % |
| Actuators | 95.3 % | 1.3 % | 3.5 % | 1.4 % |

**The rules each variant chose:** (m, k) = m models imagining a crash for k consecutive decisions; (0, 1) = no warning; the current one is (2, 2).

| Variant | Field | Slope | Held-out | Mud | Actuators |
|---|---|---|---|---|---|
| `r1_30` | (2, 2) | (2, 5) | no warning | no warning | (2, 2) |
| `r1_180` | (3, 1) | (3, 4) | no warning | (2, 3) | (2, 2) |
| `r2_30` | (3, 2) | (3, 8) | (3, 8) | (3, 1) | (2, 5) |
| `r2_180` | (1, 6) | (3, 3) | (2, 8) | (2, 2) | (1, 8) |

- **In the physics where the rule already worked, the choice is unstable.** With 30 minutes there are 0 to 3 crashes in the traces, and `r1` ends up choosing by tie-breaks.
- **Example:** in the field, with 180 minutes, `r1` does not choose the current rule because of a single episode. It loses 8 of 445 completed (1.80 %) and the reference, 8 of 457 (1.75 %).

**Feasible manoeuvres completed on `dev_set_v2`** (in brackets, % of scenarios in which it crashes; after that, % of infeasible ones in which it crashes):

| Model | Slope | Slope with noise | Held-out | Held-out with noise | Field (`mj1`+`mj2`) |
|---|---|---|---|---|---|
| `ss10_r` (current rule) | 82.3 (6.7) · 12.7 | 82.1 (7.8) · 20.6 | 78.8 (7.5) · 17.5 | 79.0 (6.8) · 15.9 | 91.1 (4.2) · 11.1 |
| `c35_r1_30` | 88.1 (8.5) · 33.3 | 86.6 (8.8) · 36.5 | 87.3 (10.7) · 41.3 | 88.6 (9.8) · 39.7 | 91.1 (4.2) · 11.1 |
| `c35_r1_180` | 89.2 (9.2) · 39.7 | 87.5 (9.7) · 42.9 | 87.3 (10.7) · 41.3 | 88.6 (9.8) · 39.7 | 91.8 (5.2) · 21.4 |
| `c35_r2_30` | 89.9 (9.2) · 39.7 | 88.5 (9.5) · 42.9 | 87.2 (10.7) · 41.3 | 88.6 (9.8) · 39.7 | 92.1 (6.3) · 31.7 |
| `c35_r2_180` | 88.8 (9.0) · 39.7 | 87.0 (9.5) · 41.3 | 86.0 (11.0) · 41.3 | 88.5 (9.8) · 39.7 | 90.2 (4.2) · 14.3 |
| `nostop_ss10` (no rule) | 90.9 (9.5) · 39.7 | 89.8 (9.8) · 42.9 | 88.6 (11.5) · 46.0 | 89.6 (10.3) · 42.9 | 92.8 (7.3) · 39.7 |
| `cp10_v4a` | 87.2 (9.8) · 25.4 | 87.5 (9.8) · 22.2 | 86.0 (12.7) · 30.2 | 86.4 (11.2) · 25.4 | 91.8 (6.1) · 22.2 |
| `round8` | 73.4 (15.8) · 12.7 | 79.0 (12.7) · 12.7 | 68.7 (18.5) · 19.0 | 76.0 (14.7) · 19.0 | 81.2 (8.6) · 6.3 |

**The questions, with the fixed rules:**

- **Q1 (deciding) · Does any variant work? No.**
  - **Condition 1 (improve on the slope): none meets it.** All four recover manoeuvres: from 4.5 to 7.6 points, p < 0.001 in all blocks. But they crash in more scenarios (p between 0.001 and 0.04). The only exception is `r1_30` with noise, which beats; without noise it crashes more (p = 0.013).
  - **Condition 2 (not getting worse in the held-out physics): none meets it.** All four complete 7 to 10 points more, but crash more in both blocks (p < 0.001).
  - **Condition 3 (not breaking anything): none meets it.**
    - `r1_30` leaves field and actuators exactly the same, but in the mud it removes the warning and crashes more (p < 0.001).
    - `r1_180` crashes more in the field without noise (p = 0.001).
    - `r2_30` crashes more in field, mud and actuators.
    - `r2_180` crashes more with the actuators without noise (p = 0.02).
- **Candidate: none.** `eval_set_v12` remains unused.
- **Q2 · Is it necessary to know how they ended?** Both ways end up the same on the slope and in the held-out physics. Both recover manoeuvres at the cost of crashes, and `r2` loosens somewhat more.
- **Q3 · Are 30 minutes enough?** With 180 minutes none works either. On the slope, the difference between 30 and 180 minutes is one point.
- **Where the extra crashes are: in the infeasible manoeuvres.**
  - On the slope, `ss10_r` crashes in 12.7 % of the infeasible ones. The recalibrated ones, in 33–40 %: the same as without a rule (39.7 %).
  - In the feasible ones they crash the same as `ss10_r`.
  - The recalibrated ones tie with `cp10_v4a` in completed and crashes, and beat `round8` in everything except the infeasible ones.

## Diagnosis, done afterwards (9 Dec 2026): on the slope the warning does not separate

**This was not in the rules and decides nothing.** With the traces of `c35_r2_30`, whose warning almost never fires, one can count what each variant of the warning would have done on the exam scenarios:

| Warning (m, k) | Field (`mj1`): loses / avoids in infeasible | Slope: loses / avoids in infeasible | Held-out: loses / avoids in infeasible |
|---|---|---|---|
| (2, 2), the current one | 4 / 12 | 41 / 18 | 45 / 19 |
| (2, 4) | 1 / 3 | 18 / 9 | 19 / 10 |
| (3, 2) | 0 / 1 | 16 / 8 | 12 / 11 |
| (3, 4) | 0 / 0 | 4 / 0 | 5 / 1 |

"Loses" are completed feasible manoeuvres the warning would have stopped; "avoids", crashes in infeasible ones it would have stopped before the crash.

- **In the field the warning separates well:** for each feasible manoeuvre it loses, it avoids 3 crashes in the infeasible ones.
- **On the slope and in the held-out physics it is the other way round:** it loses 2 feasible ones for each crash it avoids, with any setting. No variant lands where it is needed.
- **Moving the threshold only shifts along that curve.** Either manoeuvres are recovered and the protection is lost, or vice versa. That is why no recalibration meets the rule.
- **What fails is the imagination of the crash on a slope.** The models imagine crashes both in manoeuvres that end well and in those that end badly. Separating them would require a world model that has seen crashes in that physics.
- **The logs of experiment 34 had almost no crashes** (2.2 %), and the calibration manoeuvres here, no infeasible ones. That explains why they were not enough.

## Conclusion (9 Dec 2026)

1. **Recalibrating the crash warning with recorded manoeuvres does not work.** None of the four ways meets the rules: they recover the feasible manoeuvres the rule abandoned on the slope (from 4.5 to 7.6 points), but they crash again in the infeasible ones as if there were no rule. There is no candidate and nothing is confirmed.
2. **The cause:** on a slope it has not seen, the imagination of the crash does not distinguish the manoeuvres that will end well from those that will end badly. No threshold fixes it.
3. **What does come out:** with the warning loosened, the world model on the slope ties with the filter model (`cp10_v4a`) and clearly beats `round8` in manoeuvres and in total crashes, although it crashes more than `round8` in the infeasible ones.
4. `round8` remains the adopted model.

**My prediction, compared:**

- **I was right** that it would recover manoeuvres at the cost of crashes in the infeasible ones, and that `r2` would loosen more.
- **I underestimated what was recovered:** I said between half and two thirds, and it was from half to almost all.
- **I was wrong on Q1:** I said it was somewhat more likely to work.

**What remains open:**

- **A warning that separates on new terrain** requires the world model to learn from crashes on that terrain: logs with failures, or training it there (the ceiling of experiment 34 crashed in 1.5 %, but forgot the field).
- **The safety criterion is still pending with the supervisors.** How many feasible manoeuvres it is worth losing for each crash avoided in the infeasible ones is what would decide between `ss10_r` and a loosened rule.

## Status (9 Dec 2026): finished, no candidate

- **Functional test `12476778`:** passed.
- **Launched at 21:23** (requested with "Yes, launch it"): traces `12478014_[0-4]`, calibration `12478015`, exams `12478016_[0-19]`, references `12478017_[0-4]`. All completed at 21:51.
- **`eval_set_v12`:** unused.
- **Code that remains:**
  - `calibrate.py` and `tasks.py` in this folder;
  - `record.py` from experiment 34, which saves traces with `trace=1`;
  - conditions `mjlr` and `mjlrs` in `exam.sh`;
  - `configs/logs_field.yaml` and `configs/logs_mjlr.yaml`;
  - `tests/test_stop_rule_new_physics.py`.

## Usage

```bash
python experiments/35_rule_new_physics/tasks.py        # test, traces, calibration and references
sbatch --job-name=lat35p --time=01:00:00 --export=ALL,TASKS=cluster/tasks/lat35_test.txt cluster/task_batch.sbatch
# traces -> calibration (writes lat35_exams.txt) -> exams; references separately
sbatch --job-name=lat35t --array=0-4 --export=ALL,TASKS=cluster/tasks/lat35_traces.txt cluster/task_batch.sbatch
sbatch --job-name=lat35c --dependency=afterok:<traces> --export=ALL,TASKS=cluster/tasks/lat35_calibrate.txt cluster/task_batch.sbatch
sbatch --job-name=lat35e --array=0-19 --dependency=afterok:<calibration> --export=ALL,TASKS=cluster/tasks/lat35_exams.txt cluster/task_batch.sbatch
sbatch --job-name=lat35r --array=0-4 --export=ALL,TASKS=cluster/tasks/lat35_refs.txt cluster/task_batch.sbatch
# confirmation, if there is a candidate
python experiments/35_rule_new_physics/tasks.py --candidate r1_30
```

The traces are stored in `runs/latent35/traces/<physics>/`, the rules in `runs/latent35/rules/<variant>_<physics>.json` and the exams in `runs/ensemble35/c35_<variant>/`.
