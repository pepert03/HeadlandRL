# Experiment 34 · A physics the model has not seen, and fine-tuning it with driving logs

**Question:** everything confirmed about the world model is measured on terrains of the same family as those of its training. Two questions, in this order:

1. **How much does it lose in a physics it has not seen?**
2. **Where it loses, how much does it recover with a few minutes of recorded driving, without driving any more and without anyone telling it what the vehicle or the terrain is like?**

**Background.** Route 4 of the analysis of 7 December 2026: use an unseen physics as if it were "the real vehicle" and fine-tune the model with logs. Requested on 9 December with "Yes, prepare it". It is the only one of those five routes not yet started.

## What is known before starting

- **The model:** `ss10_r`, the three world models with memory of experiment 31, with the stopping rule of experiment 33. On `eval_set_v11` it completes 91.7 % without noise and 94.6 % with noise.
- **What it saw in training:** MuJoCo with the terrain drawn in each episode: grip between 0.3 and 1.0, slope up to 10°, sensor noise between none and double the nominal.
- **What has never been measured:**
  - a terrain outside those ranges;
  - actuator faults on MuJoCo. The "reserved dynamics" of experiment 11 (off-centre wheels, slow steering...) has existed since November for this, but was only written for our own simulator;
  - the world model in our own simulator, which is where round eight is measured.
- **Why it can be fine-tuned without labels.** The part of the model that predicts "what will happen after this command" learns by comparing with what really happened. For that, a log of what the sensors measured and of the commands issued is enough.

There is no prior data on how much it loses: that is why the experiment proceeds in steps, with a fixed rule for moving from one to the next.

## What is built (fixed on 9 Dec 2026, before launching)

**Three physics that no model has seen**, all three in MuJoCo (`envs/mujoco_physics.py`, `exam.sh`):

| Condition | What it is | Why it has not seen it |
|---|---|---|
| `mjr` (actuators) | field terrain (level 1) with level-1 reserved dynamics: wheels off-centre by up to 2°, steering that does not turn faster than 25°/s, steering limit clipped on one side by up to 20 %, advance up to 15 % greater than the wheels indicate | no training or filter has ever used it |
| `mjb` (mud) | grip between 0.18 and 0.28, almost flat (0–2°) | training does not go below 0.3 |
| `mjl` (slope) | slope of 11 to 15°, with good grip (0.75–1.0) | training does not go above 10° |

- **With sensor noise:** the same with an `s` (`mjrs`, `mjbs`, `mjls`), nominal noise.
- **The two terrain ones are drivable:** the drive is rear-wheel, and the vehicle climbs as long as half of the grip exceeds the slope. In mud and on the slope it exceeds it with margin (there is a test that checks this). On the hardest terrain of training, not always.
- **Of the reserved dynamics, 4 of its 6 effects are applied.** Downhill drift and heading jolts are not: in MuJoCo that comes from the terrain.

**Step A · How much it loses** (without training anything). `ss10_r`, `cp10_v4a` and `round8` in the six conditions, with `dev_set_v2`. In addition, `ss10_r` and `cp10_v4a` in our own simulator (`base` and `both`), where `round8` plays at home.

**Step B · Fine-tuning with logs**, in only one of the three physics (the rule below says which):

1. **Record logs** (`record.py`). `ss10_r` drives 180 minutes in the new physics, with nominal sensor noise, in scenarios from the training library (not those of the exam). It drives as it would when deployed: without exploring and with its stopping rule. When the rule stops, the episode's log is cut there.
   - **What is saved:** what the sensors measure, the commands and the reward. The reward is computed with the map and the guide path, as in simulation.
   - **What is not saved:** nothing about the vehicle or the terrain.
2. **Fine-tune** (`finetune.py`) each of the three models with the first 10, 30 or 180 minutes of logs, without driving any more. Two variants:

   | Variant | What it learns | What it does not touch |
   |---|---|---|
   | `m` (world model only) | predicting what will happen, the reward and the end of the episode | the encoder, the memory, the value and the policy: it proposes the same commands, but scores them and decides to stop with a corrected imagination |
   | `t` (everything) | the full training update, including the value and the policy | nothing |

   - **Mix:** each update carries half logs and half simulation data in the training conditions (6 hours, recorded the same way), so that it does not forget what it knew.
   - **How much it learns:** up to 3 000 updates, at a third of the training learning rate.
   - **When it stops, without labels:** the last fifth of the logs is held out and not learned from. Every 250 updates the world-model error is measured there, and the update with the lowest error is kept. If none improves on the untouched model, it stays untouched.
3. **The ceiling:** the three models keep training for an hour and a half inside the new physics, driving as much as they like (`train_latent.py`, resuming experiment 31). It is not a fine-tuning with logs: it says how far one could get if that physics entered training.
4. **Examine** the six fine-tuned ensembles and the ceiling, all with the stopping rule of experiment 33 unchanged.

| Name | What it is |
|---|---|
| `ss10_r` | the model without fine-tuning |
| `ra_m10`, `ra_m30`, `ra_m180` | only the world model fine-tuned, with 10, 30 and 180 minutes |
| `ra_t10`, `ra_t30`, `ra_t180` | everything fine-tuned, with 10, 30 and 180 minutes |
| `ra_ceiling` | kept training inside the new physics |
| `cp10_v4a`, `round8` | the usual references. Both adapt by themselves while driving (particle filter), without separate fine-tuning |

## Rules (fixed on 9 Dec 2026, before launching)

- **How it is measured:** `dev_set_v2` (600 scenarios, 537 feasible), scenario by scenario (exact McNemar). In each physics, two blocks: without noise and with noise.
- **The usual criteria:**
  - **beats:** completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05;
  - **falls short:** completes fewer with p < 0.05;
  - **replaces:** does not "fall short", is not more than 2 points below and does not crash more with p < 0.05.

**Step A.**

- **It "drops" in a physics** if, in either of the two blocks, `ss10_r` completes at least 3 points fewer than itself in the field (`mj1` or `mj1s`) with p < 0.05, or crashes in at least 3 points more scenarios with p < 0.05.
- **Reported:** in each physics, `ss10_r` against `cp10_v4a` and against `round8`; and in our own simulator, `ss10_r` against `round8`. The latter is the missing measurement to compare the two on round eight's home ground.
- **Physics for step B:** of those where it drops, the one losing most completed manoeuvres without noise.
- **If it drops in none,** there is no step B: the conclusion is that it copes with these three physics, and against whom is stated.

**Step B** (in the chosen physics, F; blocks: `F` without noise and `Fs` with noise).

- **"Improves":** against `ss10_r`, it beats in at least one block, and in the other it neither "falls short" nor crashes more with p < 0.05.
- **"Does not forget":** it replaces `ss10_r` in the field, in the two usual blocks (`mj1` + `mj2`, and `mj1s`).
- **Q1 (deciding) · Is half an hour of logs enough for the world model?** `ra_m30` improves and does not forget.
- **Q2 · And fine-tuning everything?** The same with `ra_t30`.
- **Q3 · How much of the way to the ceiling?** If `ra_ceiling` beats `ss10_r` in F, what part of that difference each fine-tuning recovers. If it does not beat it, the limit in F is the physics and there is nothing to recover.
- **Q4 · How many minutes are needed?** The 10 / 30 / 180 curve, descriptive.
- **Candidate:** among the six fine-tunings that improve and do not forget, the one completing most manoeuvres in F summing both blocks. If two are within half a point, the one with fewer minutes; if they tie, `m`.
- **Confirmation:** once only, on `eval_set_v12` (seed 2039, 1 200 scenarios), in F, Fs, `mj1`, `mj2` and `mj1s`. **The same decides:** the candidate improves and does not forget against `ss10_r`. It is reported against `ra_ceiling`, `cp10_v4a` and `round8`.
- **Also reported:** which update each fine-tuning chose and how the error drops on the held-out logs; how often the rule stops and how many crashes in infeasible; the breakdown by scenario type; whether `ra_ceiling` forgets the field.
- **If there is no candidate,** the conclusion is that logs like these are not enough, and what was missing according to the ceiling is stated. `eval_set_v12` is not touched. **There are no further batches.**
- **Adoption:** no model is adopted with this experiment. `round8` remains the adopted one.

**Prediction, written beforehand:**

- **Step A:** it will drop in mud and on the slope, and less or not at all with the actuators (the memory already identifies different vehicles). In our own simulator it will stay below `round8`.
- **Step B:** `m` will improve little, because the policy proposes the same commands. `t` is an unknown: learning value and policy with so little data may break it. The ceiling will be clearly above both. Most likely Q1 comes out no.

## Caveats (written before launching)

- **I defined the three physics myself,** with reasonable magnitudes but without measurements from a vehicle. They are not "the real vehicle": they are three ways of leaving what was trained.
- **Step B is done in the worst of the three.** That favours finding something to recover; it is stated as such.
- **The logs are driven by the model itself,** without exploring and stopping when its rule says so. They are narrow data: they contain almost no crashes or unusual manoeuvres. It is the realistic setting, and it may not be enough.
- **The reward of the logs is computed with the map and the guide path.** It is not a human label, but it is not only what the sensors measure either.
- **`t` learns value and policy from very little data** (10 minutes are about 25 episodes). It may come out worse than touching nothing.
- **Stopping by the error on the held-out logs** does not guarantee better driving: predicting better and driving better are not the same.
- **The stopping rule is not recalibrated.** Its thresholds are those of experiment 33.
- **The ceiling trains only in the new physics** and may forget the field. It serves as a ceiling in F, not as a model.
- **The "feasible" labels are geometric.** In mud or on the slope some manoeuvre that is feasible on paper may not be.
- **The noise is white** and **everything is still simulation.** Our own simulator is only measured in step A.
- **`dev_set_v2` has already been used many times** with these models.
- **Cost:** step A is exams (minutes; `round8`, about 20 minutes per condition). Step B, 18 fine-tunings of a few minutes and 3 training runs of an hour and a half with 32 cores.

## Step A · Result (9 Dec 2026)

**Feasible manoeuvres completed on `dev_set_v2`** (537 feasible; in brackets, % of the 600 scenarios in which it crashes):

| Condition | `ss10_r` | `cp10_v4a` | `round8` |
|---|---|---|---|
| Field (`mj1`), what was trained | 93.3 (3.0) | 94.2 (3.2) | 88.8 (5.2) |
| Field with noise (`mj1s`) | 93.1 (2.7) | 93.3 (3.0) | 92.7 (2.0) |
| Actuators (`mjr`) | 91.6 (4.0) | 92.0 (6.7) | 85.7 (8.2) |
| Actuators with noise (`mjrs`) | 92.2 (3.8) | 91.1 (5.3) | 89.0 (4.2) |
| Mud (`mjb`) | 94.8 (3.0) | 94.4 (4.2) | 80.8 (9.0) |
| Mud with noise (`mjbs`) | 95.0 (2.2) | 93.1 (5.3) | 86.4 (7.2) |
| **Slope (`mjl`)** | **82.3 (6.7)** | 87.2 (9.8) | 73.4 (15.8) |
| **Slope with noise (`mjls`)** | **82.1 (7.8)** | 87.5 (9.8) | 79.0 (12.7) |
| Our own simulator (`base`) | 92.4 (2.7) | 92.4 (3.7) | 93.1 (0.3) |
| Our own simulator with everything (`both`) | 89.6 (3.2) | 88.3 (6.0) | 91.4 (1.8) |

**The rule, applied to `ss10_r` against itself in the field:**

| Physics | Without noise | With noise | Verdict |
|---|---|---|---|
| Actuators | −1.7 points (p = 0.06); crashes +1.0 (p = 0.26) | −0.9 (p = 0.33); crashes +1.1 (p = 0.14) | copes |
| Mud | +1.5 (p = 0.08); same crashes | +1.9 (p = 0.013); crashes −0.5 | copes |
| Slope | **−11.0 (p < 0.001); crashes +3.7 (p < 0.001)** | **−11.0 (p < 0.001); crashes +5.1 (p < 0.001)** | **drops** |

- **It only drops on the slope, and step B is done there** (`mjl`). It is the only one where it drops; there was no need to choose.
- **Mud does not affect it.** It even completes slightly more than in the field, because the mud is almost flat and the field has up to 6° of slope. What costs it is the slope, not the grip.
- **How it fails on the slope:** in the feasible manoeuvres it abandons 11.9 % (in the field, 1.3 %) and runs out of time in 11.7 % (in the field, 4.5 %). As for crashing, it crashes in twice as many scenarios.

**Against the references, in each physics:**

- **Against `round8`:** it beats it in all three physics without noise (+6.0 with actuators, +14.0 in mud, +8.9 on the slope) and with noise in actuators (+3.2) and mud (+8.6). On the slope with noise it ties (+3.2, p = 0.08) and crashes less (p = 0.002). `round8` loses more than it in all three: −3 with actuators, −8 in mud, −15 on the slope.
- **Against `cp10_v4a`:** it ties in actuators and in mud, crashing less in two of the four blocks. **On the slope it falls short:** −4.8 (p = 0.005) and −5.4 (p = 0.001). The filter model, which has no memory, copes better with the unseen slope (it loses 7 points, not 11), although it crashes more (9.8 % against 6.7 %, p = 0.03 without noise).

**In our own simulator, which is the missing measurement:**

- `base`: 92.4 % against 93.1 % for `round8` (p = 0.57), but it crashes more: 2.7 % against 0.3 % (14 scenarios against 0, p < 0.001). **It ties in manoeuvres and does not replace it, because of the crashes.**
- `both`: 89.6 % against 91.4 % (p = 0.17); crashes 3.2 % against 1.8 % (p = 0.13). It replaces it according to the criterion.
- It is the first time that a world model, trained only in MuJoCo, comes close to `round8` in its own simulator. That is not enough to adopt it: it crashes more there.

**The prediction, compared:** I was right about the slope and the actuators. I was wrong about the mud (I said it would drop) and about our own simulator (I said it would stay below `round8`; it ties in manoeuvres).

## Step B · Result on the slope (9 Dec 2026)

**What was recorded and trained:**

- **Logs on the slope:** 495 episodes, 186 minutes. `ss10_r` completes 84.8 %, crashes in 2.2 % and its rule stops in 11.5 %.
- **Simulation so as not to forget:** 966 episodes, 366 minutes in the training conditions (it completes 94.7 %, crashes in 0.8 %).
- **Fine-tunings:** 18 (3 models × 2 variants × 3 budgets), between 1.5 and 4 minutes each.
- **Ceiling:** an extra hour and a half of training per model, inside the slope (about 1.6 million steps each).

**Feasible manoeuvres completed on `dev_set_v2`** (in brackets, % of scenarios in which it crashes; all with the stopping rule of experiment 33):

| Model | Slope | Slope with noise | Field | Field with noise | Crashes in infeasible (slope) |
|---|---|---|---|---|---|
| `ss10_r` (not fine-tuned) | 82.3 (6.7) | 82.1 (7.8) | 91.1 (4.2) | 93.1 (2.7) | 12.7 |
| `ra_m10` | 86.2 (10.0) | 85.7 (8.2) | 92.3 (6.1) | 95.3 (4.3) | 39.7 |
| `ra_m30` | 82.1 (7.0) | 82.5 (7.3) | 91.2 (5.2) | 94.6 (2.7) | 20.6 |
| `ra_m180` | 84.9 (8.2) | 83.8 (9.0) | 92.3 (5.8) | 94.4 (4.7) | 34.9 |
| `ra_t10` | 83.8 (11.5) | 86.4 (10.2) | 89.0 (7.5) | 92.6 (6.3) | 36.5 |
| `ra_t30` | 79.1 (7.2) | 79.0 (8.3) | 89.7 (5.0) | 90.9 (4.8) | 12.7 |
| `ra_t180` | 88.1 (8.7) | 90.3 (6.8) | 91.4 (6.4) | 92.9 (5.3) | 31.7 |
| `ra_ceiling` | 80.1 (1.5) | 79.5 (2.2) | 83.3 (1.7) | 84.9 (1.7) | 6.3 |
| `cp10_v4a` | 87.2 (9.8) | 87.5 (9.8) | 91.8 (6.1) | 93.3 (3.0) | 25.4 |
| `round8` | 73.4 (15.8) | 79.0 (12.7) | 81.2 (8.6) | 92.7 (2.0) | 12.7 |

**The questions, with the fixed rules:**

- **Q1 (deciding) · Is half an hour of logs enough for the world model? No.** `ra_m30` is the same as `ss10_r` on the slope (−0.2 and +0.4 points; p = 1 and p = 0.80). Two of its three models stayed untouched: no update lowered the error on the held-out logs.
- **Q2 · And fine-tuning everything? No.** `ra_t30` falls short with noise (−3.2, p = 0.043) and loses 3.2 without noise (p = 0.07).
- **Q3 · Way to the ceiling: it cannot be computed.** `ra_ceiling` does not beat `ss10_r` on the slope: it completes slightly fewer (−2.2 and −2.6; p = 0.24 and 0.19) and crashes much less (1.5 % against 6.7 %, p < 0.001). In addition it forgets the field (−7.7 and −8.2 points, p < 0.001), as the caveats warned. The written rule said that in that case "the limit is the physics". **The diagnosis below shows that reading is false:** the limit is set by the stopping rule.
- **Q4 · Minutes: the curve is not monotonic.** With `m`: +3.9 / −0.2 / +2.6 points with 10 / 30 / 180 minutes. With `t`: +1.5 / −3.2 / +5.8. It depends more on which update each model chooses than on the minutes.
- **`m` against `t`:** with 180 minutes `t` completes more (88.1 against 84.9, p = 0.04; with noise 90.3 against 83.8, p < 0.001). With 30 minutes it is the other way round.
- **Candidate: none.** No fine-tuning improves and also does not forget:
  - `ra_t180` is the only one that improves on the slope (+5.8 and +8.2 points, p < 0.001 in both blocks). But in the field it crashes more than `ss10_r` (6.4 % against 4.2 %, p = 0.001; with noise 5.3 % against 2.7 %, p = 0.005).
  - `ra_m10` and `ra_t10` beat it with noise, but without noise they crash more (p = 0.008 and p < 0.001).
  - `ra_m30` and `ra_m180` tie on the slope and crash more in the field.
- **`eval_set_v12` has not been used.** It is built (seed 2039) and is still the next unused exam.

**What each fine-tuning chose:**

- **5 of the 18 stayed untouched** (update 0): one model of `m10`, two of `m30`, one of `t10` and one of `t30`.
- **The error on the held-out logs drops little:** at most 9 %, and typically between 1 and 5 %. In most it rises again after the first 250–500 updates.
- **The untouched model already predicted the slope almost as well as the field:** error from 0.087 to 0.108 on the slope logs against 0.077–0.088 on the simulation data. There was little "world" to correct.

## Diagnosis, done afterwards (9 Dec 2026): the problem on the slope is the stopping rule

**This was not in the rules and decides nothing.** I did it on seeing that the ceiling did not come out above. It is 4 exams on `dev_set_v2` with the same models **without the stopping rule** (`sr_*`, `cluster/tasks/lat34_norule.txt`, job `12476213`).

| Model, without stopping rule | Slope | Slope with noise | Crashes in infeasible (slope) |
|---|---|---|---|
| Not fine-tuned, in the field (`ss10`, experiment 31) | 94.8 (5.5) | 94.4 (5.3) | — |
| Not fine-tuned (`nostop_ss10`) | 90.9 (9.5) | 89.8 (9.8) | 39.7 |
| Fine-tuned `m180` (`sr_m180`) | 90.9 (10.5) | 90.1 (11.0) | 47.6 |
| Fine-tuned `t180` (`sr_t180`) | 90.3 (12.2) | 92.6 (11.0) | 54.0 |
| Ceiling (`nr_ceiling`) | **94.4 (4.8)** | **93.5 (6.2)** | 25.4 |

- **Driving drops 4 points on the slope, not 11.** Without a rule, `ss10` goes from 94.8 % in the field to 90.9 % on the slope (p < 0.001), and crashes more (5.5 → 9.5 %).
- **The other 8.6 points are taken away by the stopping rule.** On the slope it abandons 64 feasible manoeuvres; without the rule, 44 of them are completed and 14 crash. In the field the rule costs 1.5 points; on the slope, 8.6.
- **What fires is the crash vote, not the score** (corrected on 9 Dec; it previously said it was the score thresholds). In 61 of the 64 abandonments, two of the three models imagine a crash for two consecutive decisions. On the slope they imagine a crash in 0.9 % of the decisions, twice as often as in the field (0.3–0.5 %). The score hardly drops: median 25.5 against 29.9.
- **The ceiling is indeed a ceiling for driving.** Without a rule it completes 94.4 % and crashes in 4.8 %: better than `nostop_ss10` (p = 0.003 and p < 0.001) and than `cp10_v4a` with its rule (87.2 %, p < 0.001). With the rule of experiment 33 it drops to 80.1 %: it loses 77 feasible manoeuvres and gains none.
- **Fine-tuning with logs does not improve driving.** `sr_m180` completes the same as `nostop_ss10` (90.9 against 90.9). `sr_t180` the same without noise (90.3) and slightly more with noise (92.6 against 89.8, p = 0.03), crashing more.
- **What the fine-tuning changes is how often the rule stops.** `ra_t180` abandons 5.0 % of the feasible and 33 % of the infeasible; `ss10_r`, 11.9 % and 49 %. That is why it completes more and crashes more in the infeasible ones (31.7 % against 12.7 %, p = 0.004). **The improvement of `ra_t180` on the slope is not better driving: it is a stopping rule that fires less.**

## Conclusion (9 Dec 2026)

1. **The world model copes with two of the three unseen physics** (faulty actuators and mud) and drops in the third (slope, −11 points). In all three it completes more than `round8` (on the slope with noise the difference is not significant); on the slope it stays below the filter model.
2. **Fine-tuning it with driving logs does not work as set up.** The deciding question (half an hour, world model only) comes out no. No fine-tuning improves on the slope without crashing more in the field. There is no candidate and nothing is confirmed.
3. **Why:** the world model already predicted the slope almost as well as the field, so the logs teach it hardly anything. What fails on the slope is the stopping rule: the models imagine too many crashes and the rule abandons manoeuvres the model knows how to do. The latter comes from a diagnosis made afterwards, not from the rules.
4. **Continuing to train inside the new physics does work for driving** (94.4 % without a rule), but it forgets the field and leaves the stopping rule miscalibrated.
5. **In our own simulator,** the world model ties with `round8` in manoeuvres (92.4 against 93.1 %) and crashes more (2.7 against 0.3 %). `round8` remains the adopted model.

**My prediction for step B, compared:** I was right that `m` would improve little and that Q1 would come out no. I was wrong about the ceiling: I said it would be clearly above, and with the stopping rule it is below.

**What remains open:**

- **The stopping rule does not transfer to a new physics.** What must be recalibrated is the crash vote (experiment 35). It is what costs most manoeuvres on the slope.
- **The logs contain no crashes** (2.2 %) and the fine-tuning makes the rule fire less in the field too. It has not been tried with logs that include failures.
- **Stopping by the error on the held-out logs is noisy:** with 10 minutes, the held-out part is 5 episodes.
- **I defined the three physics myself** and everything is still simulation in MuJoCo, with white noise.

## Status (9 Dec 2026): finished, no candidate

- **Functional test, `12463222`:** passed (36 min). The 14 tests of the new physics, the fine-tuning and the stopping rule pass, as do the 14 of the latent model; `ss10_r` on `mj1` ends the same, episode by episode, as in experiment 33 (600 of 600).
- **Step A, `12463244_[0-9]`:** done (requested with "Yes, after the test").
- **Step B on the slope:** logs `12466953`, ceiling `12466954`, fine-tunings `12466955`, exams `12466956`. All completed.
- **`eval_set_v12`** built (`12466957`) and unused.
- **Diagnosis without rule:** `12476213`.
- **New code that remains:** `mud` and `hillside` terrains and actuator reserved dynamics in MuJoCo (`src/headland_rl/envs/mujoco_physics.py`, `headland_env.py`, `--terrain-family` in `scripts/evaluate_regimes.py`); conditions `mjr`, `mjb`, `mjl` (and with noise) in `experiments/11_robustness/exam.sh`; `Agent.update` with `world=True` and `evaluate=True` in `experiments/21_latent/tdmpc.py`; `record.py`, `finetune.py` and `tasks.py` in this folder; `tests/test_unseen_physics.py`.

## Usage

```bash
python experiments/34_latent_new_physics/tasks.py                 # writes the tasks for the test and for step A
# functional test
sbatch --job-name=lat34p --time=02:00:00 --export=ALL,TASKS=cluster/tasks/lat34_test.txt cluster/task_batch.sbatch
# step A
sbatch --job-name=lat34a --array=0-9 --export=ALL,TASKS=cluster/tasks/lat34_physics.txt cluster/task_batch.sbatch
# step B, with the physics that comes out (for example mjb)
python experiments/34_latent_new_physics/tasks.py --physics mjb
```

The step A exams are stored, on CESGA, in each model's folder (`runs/ensemble33/ss10_r`, `runs/ensemble27/cp10_v4a`, `runs/physics20/round8`); the fine-tuned models, in `runs/latent34/<physics>/`, and their exams, in `runs/ensemble34/`.
