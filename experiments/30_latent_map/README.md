# Experiment 30 · A world model that sees the vineyard: a map of the surroundings instead of 3 numbers

**Question:** the latent world model receives the vineyard as 3 numbers taken from the map (row spacing, headland width and rows to the destination). That scheme can only describe vineyards of one shape. If instead it sees a map of what is occupied around it, does it drive equally well? And does it cope better with plot shapes that the 3 numbers cannot describe and that nobody has taught it?

**Background.** Route 2 of the analysis of 7 December 2026 (what is still hand-written in the world model), requested that day with "Meanwhile, prepare route 2". Route 1 is experiment 29 (the vehicle, with memory).

## What is known before starting

- **Today the vineyard enters with a fixed scheme:** straight parallel rows, a headland of constant width and side walls always at 2 m. Whatever does not fit in those 3 numbers, the model cannot know.
- **The oblique row end already required retraining** (experiment 13): without having seen it, the best model of the time lost 9–13 points at ±20° and 22–33 at ±30°. The angle was not added as a number: it is deduced from where the destination lies.
- **The reference latent model** (`lat4_pi`, experiment 23: 3 numbers, true vehicle, straight vineyards) completes 89.1 / 86.1 / 89.1 % on `dev_set_v2` (`mj1` and `mj2` pooled). It has never seen an oblique row end.
- **JEPA was already tried** (experiment 8) and did not help: the input was clean numbers and there was almost nothing left to predict. With a rich input, such as a map, it makes sense again.

## What is built (fixed on 7 Dec 2026, before launching)

The same as experiment 23 (small model, second batch, true vehicle, 3 seeds, 5.3 hours, final model) with two changes: a training library with more shapes and **where the model gets the vineyard from** (`tdmpc.py`, option `local_map`).

- **The vineyard's 3 numbers are masked:** in the observation they are always 0.5.
- **In exchange, the encoder receives a local occupancy map** (`src/headland_rl/envs/local_map.py`):
  - a grid of 32 × 32 cells of 0.5 m (16 m × 16 m), centred on the vehicle and rotated with it;
  - each cell gives what fraction of its area is occupied: vine rows, side walls or the outer edge of the headland;
  - it is drawn from where the vehicle really is, as a sensor looking around would see it.
- **A small convolutional network** (3 layers, about 47 000 parameters) summarises the map into 64 numbers, which enter the encoder together with the observation. The latent dynamics, reward, value and policy do not change.
- **There is no new loss and the map is not reconstructed.** Latent consistency already forces it to predict, in latent space, the summary of what will be seen after each command. This is the JEPA objective, now on an input in which there is something to predict.
- **What still enters as numbers:** the position and heading relative to the exit, the speed, the steering, where the destination lies, the gear and the vehicle's 4 true parameters.

| Variant | What it receives about the vineyard | `train_latent.py` options |
|---|---|---|
| `num` (control) | the 3 numbers, as always | `--mu real` |
| `local_map` | the local map; the 3 numbers, masked | `--mu real --map 32` |

**New training library, the same for both:** `joint_c6_obl_v1` (3 000 sampled scenarios, seed 30): skips of 1 to 6 rows, as in experiment 23, and oblique row end between −35° and +35°, as in experiment 13. With only straight vineyards the map would be another way of writing the same 3 numbers. The initial demonstrations are given by the `E_pert` and `E_pert_obl0` policies (the latter already practised the oblique row end).

In this library **the 3 numbers are enough** to describe the vineyard (the angle is deduced from the destination). The `num` variant is not at a disadvantage.

## Exams (generated before training; none shares scenarios with the library)

All are derived from `dev_set_v2` (600 scenarios, which with `mj1` and `mj2` make 1 200 episodes) with `scripts/derive_exam.py`, which re-decides with Hybrid A* which manoeuvres are feasible and discards the scenarios in which the vehicle already starts in collision.

| Exam | What changes | Do the 3 numbers describe it? | Seen in training? |
|---|---|---|---|
| `dev_set_v2` | nothing: perpendicular row end | yes | yes |
| `dev_oblique_v1` | oblique row end, drawn between −35° and +35° | yes (with the destination) | yes |
| `dev_walls1_v1` | side walls 1 m from the manoeuvre instead of 2 m | **no** | **no** |
| `dev_wedge_v1` | wedge-shaped headland: the outer edge deviates from the row end by 7.5° to 15°, to one side or the other; at mid-manoeuvre it measures the same | **no** | **no** |

- The wedge-shaped headland is new in the simulator (`CropParams.edge_angle_deg`, `geometry.headland_limit`). Without it nothing changes.
- In `dev_walls1_v1` and `dev_wedge_v1` the `num` variant receives the same 3 numbers as in the normal vineyard: it has no way of knowing that something has changed. The `local_map` variant has it in front of it.

## Rules (fixed on 7 Dec 2026, before launching)

- **How it is measured:** as in experiments 23–29. Policy alone (`plan=0`), `mj1` and `mj2` pooled, feasible manoeuvres, scenario by scenario (exact McNemar).
- **Which model represents each variant:** its median seed by completed manoeuvres, summing `dev_set_v2` and `dev_oblique_v1`. The same seed for all exams.
- **Q1 · Can the map replace the 3 numbers? (deciding)** `local_map` against `num` on `dev_set_v2` and on `dev_oblique_v1`, each separately. It **replaces** them if on both:
  - it does not complete fewer with p < 0.05;
  - it is not more than 2 points below;
  - it does not crash more with p < 0.05.
- **Q2 · Does it cope better with shapes the numbers do not describe and nobody has seen?** `local_map` against `num` on `dev_walls1_v1` and on `dev_wedge_v1`, each separately, with the usual criterion:
  - **beats:** at least 1.5 points more with p < 0.05 and without crashing more with p < 0.05;
  - **falls short:** completes fewer with p < 0.05;
  - **ties:** otherwise.
  
  There is no prediction: neither has practised with walls or edges elsewhere. What each one crashes into is also counted, as description.
- **Q3 · References (description, not deciding):**
  - `num` against `lat4_pi` (seed 0) on `dev_set_v2`: what training with more shapes costs;
  - `lat4_pi` on the three new exams: what a model that only saw straight vineyards does;
  - `round8` (the adopted model) on `dev_oblique_v1` and `dev_walls1_v1`. Not on the wedge: its hand-written simulator does not know it.
- **Q4 · Ensembles (description):** the 3 models of each variant together, as in experiment 27 (`nn10` and `gg10`: `im=10`, `pick=min`, no stopping rule), with the same criteria as Q1 and Q2.
- **What is decided:**
  - if Q1 succeeds, the map becomes the vineyard input of the next world model (together with the memory of experiment 29, if that also succeeds);
  - Q2 says whether it can additionally be claimed that it generalises to new shapes. If it does not succeed, the next step would be to train with a greater variety of shapes, in another experiment.
- **No model is adopted:** both variants receive the true vehicle, which is not available on a real vehicle. That is why there is no confirmation exam and `eval_set_v9` is not touched. The three derived exams are used once and nothing is tuned with them.
- **There are no further rounds.**

## Caveats (written before launching)

- **The map is ideal:** no occluded areas, no noise, and drawn from the true position. A real sensor does not see behind the rows.
- **With sensor noise (`mj1s`) the comparison is not even:** the map shows where the rows really are even if the measured position has error; the numbers do not. It is given separately and does not decide.
- **0.5 m resolution:** the rows are 0.5 m wide and the clearance in the row is a matter of centimetres. The fine detail still comes from the position and the destination, which enter as numbers.
- **16 m window:** in long skips the destination row is not visible at the start.
- **The far end of the crop is not in the map:** the simulator cuts at 5 m inside the row, but there is nothing physical there.
- **The position relative to the exit and the destination still arrive as numbers.** This experiment only replaces the description of the vineyard.
- **The vehicle is the true one** in both variants, to measure only the vineyard.
- **The model with the map does fewer updates in the same time:** the convolutional network is costly. The updates and steps of each variant are given next to each result (see the functional test).
- **Only MuJoCo** and a single family of terrains, as since experiment 21.
- **Two new shapes, not all:** closer walls and a wedge-shaped headland. Curved rows, gaps or isolated obstacles are left out.
- **Cost:** one library, three derived exams and 6 training runs of 5.3 hours.

## Status (8 Dec 2026): finished (result at the end)

- **Data, done on 7 Dec:**
  - library `joint_c6_obl_v1`: 2 946 scenarios with a manoeuvre out of 3 000 sampled (56 minutes);
  - `dev_oblique_v1`: 594 scenarios, 552 feasible (6 discarded for starting in collision);
  - `dev_walls1_v1`: 574 scenarios, 461 feasible (26 discarded; with the walls at 2 m, 517 were feasible);
  - `dev_wedge_v1`: 600 scenarios, 543 feasible (with the normal headland, 537).
- **The first functional test failed (7 Dec) and nothing was launched,** as planned. What failed was a badly designed toy check, not the model:
  - it gave it 800 updates to learn a reward visible only in the map, and with the default learning rates about 4 000 are needed;
  - measured on 8 Dec: with 4 000 updates, or with 800 and a learning rate 10 times higher, it learns it fully (correlation 0.999), and the level can be read from the latent with a linear fit (R² from 0.41 to 1.00);
  - the check now uses the 10-times-higher rate.
- **Second test (8 Dec), `12446672`: everything works.**
  - all 37 checks pass;
  - the two 12-minute training runs and the two small exams (policy alone and ensemble) finish correctly;
  - with 12 minutes of training the model with the map already completes 20–27 % of the manoeuvres of `dev_set_v2` (`mj1`);
  - memory used: 6.3 GB (48 GB are requested because, when the transition buffer fills up, the maps take another 6 GB);
  - the job was marked as failed because of its last command, which only printed a summary, and that cancelled the chain. Already fixed in `lat30_test.txt`.
- **Speed, measured in the test** (10 minutes, same cores):

  | Variant | Updates | Steps collected |
  |---|---|---|
  | `num` | 17 495 | 271 869 |
  | `local_map` | 10 548 | 272 288 |

  **The model with the map does 60 % of the updates** in the same time (the convolutional network is costly) and collects the same data. The comparison remains at equal time, as fixed: it is a disadvantage for `local_map` and will be given next to each result.
- **Launched on 8 Dec,** after reviewing the test: training runs `12446920_[0-5]` and exams `12446921_[0-12]`.
- **The new code is in a separate copy on CESGA** (`$STORE/HeadlandRL/tmp30`), so as not to change the files used by experiment 29. When both finish, the main folder is synchronised and the copy deleted.

## Usage

```bash
# data: library and derived exams
sbatch --time=04:00:00 --job-name=lat30b --export=ALL,MODE=joint,N=3000,SEED=30,LANES=6,ANGLE=35,NAME=joint_c6_obl_v1 cluster/library.sbatch
sbatch --job-name=lat30d --array=0-2 --export=ALL,TASKS=cluster/tasks/lat30_data.txt cluster/task_batch.sbatch
# functional test
sbatch --job-name=lat30p --mem=48G --array=0 --export=ALL,TASKS=cluster/tasks/lat30_test.txt cluster/task_batch.sbatch
# training runs (6) and exams (13 tasks)
J=$(sbatch --parsable --job-name=lat30 --mem=48G --array=0-5 --export=ALL,TASKS=cluster/tasks/lat30_train.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=lat30e --array=0-12 --export=ALL,TASKS=cluster/tasks/lat30_dev.txt cluster/task_batch.sbatch
```

Results in `runs/latent30/{num,local_map}/seed_<n>/` and `runs/ensemble30/<model>/<condition>/exam_<exam>/`.

## Result (8 Dec 2026)

**In one line:** the map replaces the vineyard's 3 numbers, and does better, on the shapes it has practised and on the wedge-shaped headland; but **with the walls closer it breaks down** (it completes 1 %). Seeing the vineyard is not enough to cope with any new shape.

All 6 training runs and 13 exams finished correctly. `mj1` and `mj2` pooled; manoeuvres completed and, in brackets, crashes:

| Model | `dev_set_v2` (straight) | `dev_oblique_v1` | `dev_walls1_v1` | `dev_wedge_v1` | Updates (thousands) |
|---|---|---|---|---|---|
| `num` (3 numbers), seed 0 | 81.8 (17.6) % | 76.7 (16.9) % | 34.4 (67.2) % | 78.9 (20.5) % | 572 |
| `num`, seed 1 | 73.2 (8.7) % | 70.5 (7.9) % | 43.5 (52.6) % | 68.2 (15.2) % | 479 |
| **`num`, seed 2 (median)** | **72.9 (17.3) %** | **70.9 (15.2) %** | **51.6 (47.4) %** | **68.9 (22.4) %** | 544 |
| `local_map`, seed 0 | 89.5 (8.1) % | 87.2 (10.1) % | 6.0 (61.6) % | 87.9 (9.1) % | 332 |
| `local_map`, seed 1 | 74.7 (21.4) % | 73.1 (20.9) % | 3.7 (62.3) % | 71.5 (23.9) % | 231 |
| **`local_map`, seed 2 (median)** | **87.5 (7.4) %** | **83.4 (8.5) %** | **1.3 (40.3) %** | **86.1 (7.3) %** | 314 |
| `nn10` (3 with numbers) | 88.5 (6.4) % | 86.5 (7.1) % | 37.5 (64.9) % | 83.2 (13.5) % | |
| `gg10` (3 with map) | 90.8 (7.7) % | 89.9 (7.9) % | 3.9 (49.8) % | 89.5 (7.8) % | |
| `lat4_pi` seed 0 (only saw straight vineyards) | 89.1 (6.2) % | 36.6 (32.3) % | 60.3 (47.6) % | 84.3 (12.8) % | |
| `round8` | 81.2 (8.6) % | 75.7 (8.8) % | 64.4 (7.7) % | not possible | |

All collected between 5.4 and 6.1 million steps in 5.2 hours. The model with the map did 58 % of the updates of the one with numbers, as in the test.

- **Median seed** (summing `dev_set_v2` and `dev_oblique_v1`): seed 2 in both variants (`num`: 1 726 / 1 564 / 1 566 manoeuvres; `local_map`: 1 924 / 1 609 / 1 861).
- **Q1 · Can the map replace the 3 numbers? Yes, and it also beats them.**
  - `dev_set_v2`: 87.5 % against 72.9 % (+14.6 points; 202 scenarios for and 45 against, p < 0.0001) and it crashes less (7.4 % against 17.3 %, p < 0.0001);
  - `dev_oblique_v1`: 83.4 % against 70.9 % (+12.5; 198 / 60, p < 0.0001) and it crashes less (8.5 % against 15.2 %, p < 0.0001).
- **Q2 · Does it cope better with shapes nobody has seen? One yes and one no.**
  - **Wedge-shaped headland: beats.** 86.1 % against 68.9 % (+17.2; 230 / 43, p < 0.0001) and it crashes less (7.3 % against 22.4 %). `num` crashes 72 times into the outer edge, which it does not see; `local_map`, 8.
  - **Walls at 1 m: falls short.** 1.3 % against 51.6 % (8 / 472, p < 0.0001). The three seeds with the map stay between 1 and 6 %.
  - **What happens with the walls close** (feasible manoeuvres, median seed): it hardly crashes into the walls (28 times; `num`, 286; `lat4_pi`, 346), so it sees them. But in 57 % it runs out of time: it drives a median of 22 m, makes 8 segments and stops 1.1 m from the goal without entering. In another 38 % it ends up crashing into a row. It had never seen a wall so close to the destination row and does not know how to finish the manoeuvre.
- **Q3 · References (description):**
  - **Training with more shapes costs the model with numbers a lot:** `num` completes 16.2 points fewer than `lat4_pi` on the straight vineyards (72.9 % against 89.1 %; 38 / 212) and crashes more (17.3 % against 6.2 %).
  - **It does not cost the model with the map:** 87.5 % against 89.1 % for `lat4_pi` (48 / 65, p = 0.13), and it also handles the oblique ones.
  - `lat4_pi`, which only saw straight vineyards: 36.6 % on oblique, 60.3 % with the walls close and 84.3 % on the wedge.
  - `round8`: 75.7 % on oblique and 64.4 % with the walls close, crashing little (8.8 and 7.7 %). On oblique `local_map` beats it (+7.7; 161 / 76, p < 0.0001, same crashes).
- **Q4 · Ensembles (description):** `gg10` against `nn10`, the same picture with a smaller gap.
  - straight: 90.8 % against 88.5 % (+2.2; 49 / 25, p = 0.007), crashes 7.7 % against 6.4 % (p = 0.10): replaces;
  - oblique: 89.9 % against 86.5 % (+3.4; 74 / 37, p = 0.0006): replaces;
  - wedge: 89.5 % against 83.2 % (+6.3; 91 / 23), crashes 7.8 % against 13.5 %: beats;
  - walls at 1 m: 3.9 % against 37.5 %: falls short.
  - On straight vineyards `gg10` ends up like `lat4_pi` (90.8 % against 89.1 %, p = 0.06) and 9.6 points above `round8`.
- **With sensor noise (`mj1s`, not deciding):** `local_map` 89.2 % (5.5 %) and `num` 78.8 % (15.0 %); `gg10` 93.1 % and `nn10` 90.1 %. Here the map is ideal, as the caveat warned.
- **Time per decision** (policy alone): 0.4 ms with numbers and 1.5 ms with the map.

**What must be read with care:**
- **The seeds scatter a lot.** `num` ranges from 73 to 82 % and `local_map` from 75 to 90 %. Seed by seed the map wins in 2 of 3; in seed 1 it completes about the same (+1.5 points) but crashes much more (21.4 % against 8.7 %).
- **Seed 1 of the map was the one that learned least:** 231 000 updates against 314 000–332 000 for the other two; it landed on a slower node.
- **The map's advantage over the numbers is partly a weakness of the numbers:** with the oblique row end in training, the model with numbers drops 16 points on what it already knew.

**Conclusion, with the fixed rules:**
- **Q1 succeeds:** the map becomes the vineyard input of the next world model.
- **Q2 does not allow saying that it generalises to new shapes.** It copes with the wedge and not with the close walls. As planned, the next step would be to train with a greater variety of shapes (for example, walls at sampled distances), in another experiment.
- **No model is adopted** and there are no further rounds. The three derived exams are now used.
- The caveats still stand: ideal map, true vehicle and only MuJoCo.
