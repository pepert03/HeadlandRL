# Experiment 39 · What the paper's review asks for

**Status (21 Dec 2026): closed.** A–D are in the paper. E: `t20` (charged for each segment beyond the fifth) was chosen on the development set and confirmed on `eval_set_v13`; it is the paper's final world model. F and G: ten ensembles of `t20` (seeds 0–29) were examined on `eval_set_v13`; the paper reports their mean ± standard deviation (`figures_mean.py`) and each ensemble in an appendix. Details of each part below.
- **A:** F_pert completes on average 44.8–55.6 % depending on the condition (standard deviation ≈10, seeds between 23.9 and 65.7). The world model beats all ten in the 11 conditions. Prediction met.
- **B:** `ss10_r_b` and `ss10_r_c` beat `round8` in the field without noise and in the four unseen physics (Holm p < 10⁻¹⁰) and tie in our own simulator (+0.1 and +1.0, p ≥ 0.11); in the field, within 2.4 points across the three. Predictions met. `ss10_r` is the most cautious: it completes less in 6 of 7 groups and crashes less in 5. Mean of the three: 91.7 % in-house, 92.4 % field, 82.5–94.7 % unseen physics; on the slope they differ by 8–9 points.
- **C:** `E_pert_mj30`, median of 3 seeds in dev (field): 68.5 % (33.1 % crashes), range 67.6–70.3; with noise 70.6 %. It improves 12.2 points over `E_pert_mj` (56.3): the prediction (<10) narrowly fails; it remains 20 points below the model with memory (88.9). Seed 2 lost 4 conditions of the v12 exam due to a failure when creating folders; repeated separately (12681307).
- **D:** `opt_c` chosen (82.1 % in dev). On v12 it completes 65.3–82.1 %; `ss10_r` beats it in all 8 blocks (11–19 points, Holm p < 10⁻¹⁶), also with ≤5 segments. Prediction met.

**Purpose.** An external review of the paper (17 Dec) points out four gaps that cannot be fixed by writing:

| Part | Gap | What is done |
|---|---|---|
| **A** | F_pert appears in the final comparison with a single seed, and a good one | run the other nine through the same exam |
| **B** | the final world model is a single ensemble of three models | train two more ensembles, with seeds 3–5 and 6–8 |
| **C** | the PPO policy fine-tuned in MuJoCo drove six times less than the world model, and with a different library | fine-tune it with the same time, the same library and the same noise |
| **D** | there is no trajectory-optimisation planner | program one and give it the same as MPPI |

**Background.** Requested on 17 Dec 2026: "Prepare the remaining experiments from the review and set them all running tonight on CESGA".

## Rules (fixed on 17 Dec 2026, before launching)

**For all**

1. **Exam:** `eval_set_v12`, 1 200 scenarios, 1 070 feasible, the 11 conditions of experiment 36. **Already used** (10 and 17 Dec). It is valid for this because no system is chosen or tuned with it, but the paper must say these are later additions.
2. **The usual criteria** (README of 36): beats, replaces, falls short.
3. **Everything is published,** whatever the outcome.

**A. F_pert, ten seeds.** Nothing is chosen. Mean, standard deviation, minimum and maximum by condition are reported, and they replace seed 0 in the main table. *Prediction:* the mean falls below seed 0, and the world model beats all ten in the 11 conditions.

**B. Two more ensembles.**
- Same configuration (`train_lat_mj_c6s.yaml`, memory of 32, 5.3 h, 32 cores) and other seeds. They are called `ss10_r_b` (3, 4, 5) and `ss10_r_c` (6, 7, 8). The grouping is fixed here; the best combination is not searched for.
- **The thresholds of the stopping rule are not recalibrated:** `veto=-12`, `abort=-42`, 2 votes out of 3 in 2 consecutive decisions. They were chosen with the first ensemble; here we also measure whether they work for others.
- `ss10_r` remains the paper's system. The others measure the variation; if one comes out better, it does not replace it.
- *Prediction:* both beat `round8` in the field without noise and in the four unseen physics, and do not beat it in our own simulator. Across the three ensembles, less than 4 points of difference in the field.

**C. PPO with the same time in MuJoCo** (`E_pert_mj30`).
- 3 seeds. It starts from `E_pert`, like `E_pert_mj`, and drives 3 × 10⁷ steps of 0.1 s: 3 × 10⁶ s, the same as the world model. Library `joint_c6_v1` and sensor noise between 0 and 2 times nominal, also like it. It receives the true vehicle parameters.
- 32 simulators with 256 steps each, instead of 8 with 1 024: the same batch per update, and it fits in one night.
- It is measured on `dev_set_v2` (`mj1`, `mj2`, `mj1s`), which is where the ablation table is, and also on the exam. Median and range are reported.
- *Prediction:* it improves less than 10 points over `E_pert_mj` (56.3 %) and stays far from the standalone model with memory (88.9 %).

**D. Trajectory optimisation** (`opt`). Below, its components and its variants, fixed before looking at the full development run.
- **Tuning only on `dev_set_v2`,** conditions `base` and `mj1`. The variant that completes the most feasible manoeuvres adding both is chosen. If several are within 1 point, the one that crashes less. This is the MPPI rule.
- The exam launches by itself, chained, with the variant chosen by the program.
- *Prediction:* `ss10_r` beats `opt` in all eight blocks.

### The optimiser (`trajopt.py`), and its variants

Hybrid A* gives the starting manoeuvre: how many segments and in which direction. With that fixed, a nonlinear program searches for the wheel steering along the path and the length of each segment that make the manoeuvre short, smooth and with clearance. Constraints: not colliding, how far the wheels steer, how fast they steer and ending at the goal. Every 0.5 s everything remaining is reoptimised, from where the vehicle is and with the vehicle identified by the filter.

| Component | What it uses |
|---|---|
| Vehicle, internal model and path | those of `mppi`: the particle filter of `round8`, the same simulator and Hybrid A* with clearance of 0.20, 0.10 or 0 m |
| Computation | nonlinear least squares with a trust region and increasing penalty (the TEB formulation, Rösmann et al.) |
| Tracking | the tracker of the classical baseline |
| Safety | before following a plan it simulates it with 5 vehicles from the filter; it brakes if the crash comes in fewer than `safe_steps` steps |
| Getting stuck | stopped and without a good plan, it replans; up to 6 times, like `mppi` |

Variants (fixed on 17 Dec at 04:15, with about 20 scenarios seen on the laptop for debugging):

| Name | Steering it may use | Crash that forces braking | Clearance sought |
|---|---|---|---|
| `opt_a` | 95 % | within 5 s | 0.20 m |
| `opt_b` | 95 % | any | 0.20 m |
| `opt_c` | 100 % | within 5 s | 0.20 m |
| `opt_d` | 95 % | within 8 s | 0.30 m |
| `opt_e` | 90 % | within 5 s | 0.20 m |

## Part E · A world model that is also asked not to exceed five segments

**Why.** Requested by the user on 17 Dec: improve the world model to recover the conclusions that lost weight. With the criterion of five segments or fewer, `ss10_r` falls below `round8` in our own simulator (82.6 against 87.2 %) and ties with `round8_nocorr` in the field (84.1 and 85.0 %). The planner explicitly prefers manoeuvres of up to five segments; the world model was never asked to.

**What changes.** The reward: each gear change from the fifth segment on costs more. And the model knows how many changes it has made, because without that it cannot know when it has to pay. This takes one of the four vehicle slots, which were masked. Everything else is `ss10_r`: network, library, noise, hours, ensemble of three and stopping rule with the same thresholds.

| Candidate | Cost of each surplus segment | Also |
|---|---|---|
| `t20` | 20 (completing is worth 100) | |
| `t50` | 50 | |
| `t20i` | 20 | measures the terrain inclination, with 0.3° of noise (an inclinometer) |

`t20i` comes from another limitation of the paper: on the slope the stopping rule fails and the model does not measure the gradient.

**Rules (fixed on 17 Dec 2026 at 04:20, before training):**

1. **Chosen on `dev_set_v2`,** with `base`, `sensors`, `mj1`, `mj2` and `mj1s` together. A candidate is valid if, against `ss10_r`, it does not complete more than 1 point less and does not crash more with p < 0.05.
2. Of the valid ones, **the one that completes the most feasible manoeuvres with five segments or fewer.** `t20i` uses one more sensor than the other systems, so it is chosen only if it beats the best of the others by 1 point or more.
3. It must improve on `ss10_r` in that criterion, with p < 0.05. **If none is valid, there is no candidate** and the paper stays as it is.
4. **Confirmation on a new exam, `eval_set_v13`** (seed 2040, same distribution as v12). v12 is not valid: this idea came from looking at it. The candidate, `ss10_r`, `round8`, `round8_nocorr`, `mppi`, `opt`, `classical` and the ten seeds of F_pert are examined, in the 11 conditions, once only. If there is no candidate, the exam is not used.
5. **Claims, with the usual criteria:**

   | | Candidate against | What is measured | Blocks | Prediction |
   |---|---|---|---|---|
   | E1 | `round8` | completing | field without noise and the four unseen | beats |
   | E2 | `round8_nocorr` | completing | field without noise, actuators and mud | beats |
   | E3 | `round8` and `round8_nocorr` | completing in ≤ 5 segments | field without noise and mud | beats |
   | E4 | `round8` | completing in ≤ 5 segments | our own simulator | does not fall below (p ≥ 0.05) |

6. **Whatever does not hold is reported anyway.** The v12 figures are not removed from the paper.

## Part F · Two more ensembles of `t20`

**Why.** Requested by the user on the night of 17 Dec, after `t20` became the paper's final model with the comparison on `eval_set_v13`. So far `t20` is a single ensemble of three models (seeds 0–2), so it is not known how much the result varies with other seeds. The same was done with `ss10_r` (part B).

**What is done.** Six more models are trained with the same recipe (`configs/train_lat_mj_c6s_t20.yaml`, `--segments`, 5.3 h each): seeds 3–5 form `t20_b` and 6–8 `t20_c`. Each ensemble is examined once on `eval_set_v13`, in the 11 conditions, with the same stopping rule and the same thresholds (`veto=-12`, `abort=-42`, 2 votes out of 3 in 2 consecutive decisions). Tasks: `cluster/tasks/rev39f_train.txt` and `rev39f_exam.txt`.

**Rules (fixed on 17 Dec 2026 at 20:30, before launching):**

1. **Nothing is chosen.** The paper's model remains `t20` (seeds 0–2) whatever happens; the other two ensembles only measure the variation. That is why v13 can be reused: it is not used to decide.
2. **E1–E4 are checked** (part E) with each ensemble against the same rivals as in v13, with the usual criteria.
3. **What goes into the paper** is the range of the three ensembles in the main figures (completing and crashes in the field, unseen physics and our own simulator; completing in ≤ 5 segments), in the limitations sentence that currently says this variation has not been measured. If any ensemble does not meet any of E1–E4, it is said which.

## Part G · Ten ensembles of `t20`

**Why.** At the meeting on 17 Dec, Sergio asked for mean and standard deviation with the same number of runs (ten seeds) for what is learned. With three ensembles (part F) the result varies quite a lot, especially `t20_c`. On 18 Dec the user asked to reach ten ensembles.

**What is done.** 21 more models with the same recipe as part F (seeds 9–29, 5.3 h each). Each three consecutive seeds form an ensemble: 9–11 `t20_d`, 12–14 `t20_e`, …, 27–29 `t20_j`. Each ensemble is examined once on `eval_set_v13`, with the same stopping rule and the same thresholds. Tasks: `cluster/tasks/rev39g_train.txt` and `rev39g_exam.txt`.

**Rules (fixed on 18 Dec 2026, before launching):**

1. **Nothing is chosen and no ensemble is removed.** All ten are used (`t20`, `t20_b` … `t20_j`) even if one comes out badly.
2. **What goes into the paper is the mean ± standard deviation of the ten ensembles** in the final table, instead of the `t20` ensemble alone, and the figures in the text become that mean. Comparisons with each rival are made ensemble by ensemble (sign test by scenario, Holm over the 8 blocks), and the number of the ten in which the difference is significant is reported.
3. **An appendix table** gives each ensemble separately, like the ten seeds of F\textsubscript{pert}.
4. **Without stopping rule.** Each ensemble is also examined without the stopping rule (`_sr`, tasks `rev39h_nostop_bc.txt` and `rev39h_nostop.txt`), so that the «no stop» column of the final table is the same mean.
5. If a training run fails, it is relaunched once with the same seed; if it fails again, results are reported with the ensembles available.

**Incident (19 Dec).** The 21 training runs failed on 18 Dec around 12:20, after about 2 h, because of the file-count quota of `$STORE` (301 000; each training run stores about 3000 data files). The exams that depended on them never ran. To free files without losing data, the `data/` folder of the closed experiments (`latent37`, `latent37c`, `latent39`, `latent39t20i`, `latent39t50`) was packed into one `data.tar` per model, checking that the number of files matches before removing the loose ones (`cluster/pack.sh`). They are relaunched once (rule 5) with the same tasks: each training run resumes from its last `checkpoint.pt`, as `train_latent.py` provides.

**Outcome (20 Dec).** The relaunched runs resumed from their checkpoints, but the time limit counted from the restart, so the 21 models trained between 5.3 and 6.9 h instead of 5.3 h before the file quota stopped them again. They were kept as they were (decision of 20 Dec): their data were packed into `data.tar` and all ten ensembles were examined with and without the stopping rule. Across the ten ensembles the standard deviation is 1.1–1.8 points per condition (3.2 on the hillside and 4.5 on the hillside with actuator faults), against about 10 for single F\textsubscript{pert} policies; the seven ensembles trained longer do not score higher than the first three. Tables: `figures_mean.py`.
