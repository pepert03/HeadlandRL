# 14 · Foundations: is a single policy's ceiling due to the method or to the training?

**Why (25 Nov 2026).** The review of 25 November left three doubts that condition the next phase (learned world model):

1. A single policy stays at 58 %, with ±11 points between repetitions. This could be a limit of the method or of how it is trained: 8 simulators at once, 10 million steps, and neither the network inputs nor the reward normalised.
2. The classical solution it is compared with (43–66 %) receives neither the filter nor the internal simulator. It is unknown whether the learned policies are needed or whether imagining with classical candidates would suffice.
3. Everything is measured in our simulator.

This experiment tackles all three, in that order. **The criteria are fixed before training or examining anything.**

## Part A · Training a single policy properly

### What may be going wrong (read in `scripts/train.py`)

- **Unnormalised inputs.** The policy receives positions in metres (from −10 to 20) alongside numbers between 0 and 1. The first-layer neurons (tanh) saturate with large inputs.
- **Unnormalised reward.** Completing the manoeuvre is worth +100 and colliding down to −60. The critic error is huge at first, and gradient clipping (`max_grad_norm: 0.5`) is applied to policy and critic **together**: while the critic is badly wrong, the policy step shrinks in the same proportion.
- **Little data per update.** 8 simulators × 1,024 steps = 8,192 samples, in minibatches of 256.
- **The wide network did worse** (E_pert_large, 46 %). This is what is reported for PPO when widening without layer normalisation or lowering the learning rate [CHAIN, in `docs/state_of_the_art.md`].

### Variants

All start from `E_pert_val` (the oracle with the corrections of 17 November) and change only what is stated. 10 repetitions each.

| Condition | What changes | Cost relative to E_pert_val |
|---|---|---|
| `E_pert_val` | Nothing: reference (already trained) | ×1 |
| `E_pert_norm` | Inputs scaled to [−1, 1] with the known bounds of each one, and normalised reward | ×1 |
| `E_pert_norm_ln` | The above + layer normalisation (LayerNorm) in policy and critic | ×1 |
| `E_pert_batch` | `E_pert_norm` + 4 times more data: 32 simulators, minibatches of 1,024 and 40 million steps (same number of updates) | ×4 |
| `E_pert_batch_wide` | `E_pert_batch` + LayerNorm + 256 neurons per layer with half the learning rate | ×4 and larger network |

How it is implemented:

- **Input scaling** (`ppo.norm_obs`): a fixed layer at the start of the network (`headland_rl.networks.ObsScaler`), with no statistics to learn. The saved model carries it inside, so the exam does not change.
- **Normalised reward** (`norm_reward`): SB3's `VecNormalize` on the reward only. It affects training only.
- **LayerNorm** (`ppo.layer_norm`): `headland_rl.networks.ActorCriticLN`.
- With the three options off, training is exactly the usual one.

### Exam and criterion (fixed on 25 Nov 2026, before training)

- **Exam:** `eval_set_v2` (600 scenarios, 541 feasible), medium perturbations (condition `base` of `experiments/11_robustness/exam.sh`), as an oracle (it receives the true vehicle). Secondary: no perturbations and maximum ones.
- **Main measure:** feasible manoeuvres completed, mean over the 10 repetitions.
- **"Raises the ceiling":** a variant beats `E_pert_val` by at least **5 points** with p < 0.05 (Welch's t across repetitions).
- **"Is more reliable":** its spread across repetitions is at most **half** that of `E_pert_val` and no repetition falls below 40 %.
- **What is adopted:** the cheapest variant meeting "raises the ceiling" becomes the training recipe for the following lines of work. If it only meets "is more reliable", it is adopted anyway for that reason and reported as such.
- **If none meets it:** the ceiling does not come from these four things. It is reported as a negative result and no more variants are tried on this exam.
- **Also reported:** interquartile mean with bootstrap interval, collisions, segments, steering roughness and how many repetitions finish the curriculum.
- **Nothing is tuned on the exam:** the four variants and their values are fixed here.

### What comes next depending on the result

*(Result, 26 Nov: `E_pert_batch` and `E_pert_norm` are not usable for this comparison because of the input scaling; their clean version, `E_pert_win_batch` against `E_pert_win`, does improve: +9.8 points.)*

- If `E_pert_batch` improves on `E_pert_norm`: a batched training environment on `BatchSim` is worthwhile (20,000–75,000 steps/s on one core, against ~3,850 with 9), to train with a hundred times more data.
- The new policies do not fit as they are into the pool of experiment 10: `Actors` (in `experiments/10_rollout/simulator.py`) assumes the usual network. The scaling and LayerNorm would have to be added to it.

### Amendment of 25 Nov (before any exam exists)

**What was seen in the training logs**, with the four variants half trained:

- `E_pert_norm` and `E_pert_norm_ln` **get stuck in all 20 repetitions**: at 5–6 million steps the curriculum is still between 22 % and 28 % of the manoeuvre. The reference finishes it around 3 million.
- The immediate cause is that **exploration collapses**. Repetition 0 (KL = how much the policy changes in one update; spread = how much it varies its commands to explore):

  | | KL per update | Spread of the commands |
  |---|---|---|
  | `E_pert_val` (reference) | 0.014 → 0.10 | 0.33 → 0.21 |
  | `E_pert_norm` | 0.017 → more than 1 | 0.22 → **0.01** |
  | `E_pert_norm_ln` | 0.08 → more than 3 | 0.10 → **0.00** |
  | `E_pert_batch` (4 times more data) | 0.012 → 0.015 | 0.22 → 0.17 |
  | `E_pert_batch_wide` (at 12 % of training) | 0.018 → 0.067 | 0.32 → 0.16 |

- **Interpretation.** Without normalisation, the huge critic gradient shrank the policy step as a side effect. The usual learning rate (3·10⁻⁴) only worked thanks to that accidental brake. Normalising the reward removes the brake and, with minibatches of 256, the policy moves too much in each update. With minibatches of 1,024 (`E_pert_batch`) this does not happen.

**What is added.** Three variants identical to the previous ones plus a learning rate that adapts so that each update moves the policy by a KL of 0.01 (`kl_adaptive: 0.01`; `AdaptiveKLCallback` in `scripts/train.py`). It is the rule and default value of RSL-RL / legged_gym, not tuned to anything of ours:

| Condition | What it is |
|---|---|
| `E_pert_norm_kl` | `E_pert_norm` + adaptive step |
| `E_pert_norm_ln_kl` | `E_pert_norm_ln` + adaptive step |
| `E_pert_batch_wide_kl` | `E_pert_batch_wide` + adaptive step |

**What does not change.** The exam, the reference and the criterion. The four original variants are allowed to finish and are examined the same way; if they end up stuck, that is reported. `E_pert_batch` needs no amendment: its KL is already around 0.01.

**Why this is not tuning to the exam.** The decision comes from the training logs (curriculum, KL and spread), when no variant had yet been examined.

### PPO hyperparameter search (25 Nov; chosen with validation, never with the exam)

**Why.** The logs suggest that no variant will meet the criterion, but for a reason that does not answer the question: the PPO hyperparameters were set for unnormalised training. The variants with the step adapted to a KL of 0.01 are stable but slow (curriculum at 30 % after 7 of 10 million steps), and the one with 4 times more data is healthy but slow. Before closing part A, reasonable hyperparameters must be found.

**Yardstick: the reference's validation.** Each training run is validated every 320,000 steps on 200 scenarios of the training library held out from it, always the same ones. `E_pert_val` reaches **72–75.5 %** there in 9 of its 10 repetitions (73.8 % on average in repetitions 0–2; the tenth did not learn) and exceeds 50 % between 2.6 and 5.1 million steps. That regularity contrasts with the exam (20–71 %): what varies between repetitions is how well they generalise, not how much they learn.

**Three suspects that the search separates:**

- *Input scaling.* Mapping positions to [−1, 1] with their bounds (−10 to 20 m) leaves the arrival tolerance (0.30 m) at 0.02 units: the network needs much more precision than with metres.
- *Exploration.* Without normalisation, the spread of the commands barely moved (0.33 → 0.21). With normalisation, it drops to 0.01.
- *Step size.* The reference changed the policy by a KL of 0.02–0.10 per update; 0.01 is too cautious.

**Seven configurations,** all with normalised reward, 3 repetitions each (0, 1 and 2), same budget as `E_pert_val`:

| `E_busq_k` | Inputs | Exploration floor (`std_min`) | Learning rate |
|---|---|---|---|
| 1 | scaled | no | adapted to KL 0.03 |
| 2 | scaled | 0.2 | fixed (3·10⁻⁴) |
| 3 | scaled | 0.2 | adapted to KL 0.03 |
| 4 | unscaled | no | adapted to KL 0.03 |
| 5 | unscaled | 0.2 | fixed |
| 6 | unscaled | 0.2 | adapted to KL 0.03 |
| 7 | unscaled | no | fixed (only the reward normalised) |

The floor of 0.2 is where the reference's spread ends up; 0.03 is within what the reference moved per update.

**Selection rule, fixed before launching** (`choose.py`):

- the winner is the configuration with the highest mean, over its 3 repetitions, of the best validation success;
- if two are within 1 point, the one that first exceeds 50 % validation;
- **it only proceeds to confirmation** if it is at most 2 points below the reference on those same repetitions (i.e. 71.8 % or more).

**Confirmation.** The winner is trained again with 10 repetitions (`E_pert_win`) and also with 4 times more data (`E_pert_win_batch`), and both take the exam with the part A criterion, without touching anything.

**If none passes:** it is reported that, within this search, normalising does not match the usual training, and part A is closed with a negative result.

**Search result (25 Nov, night; `choose.py`).** Success on the 200 validation scenarios, best value of each repetition:

| Configuration | Best validation (mean) | Per repetition | Exceeds 50 % at (M steps) | Curriculum finished |
|---|---|---|---|---|
| Reference (`E_pert_val`, unnormalised) | 73.8 % | 74.0 / 73.0 / 74.5 | 2.9 / 3.2 / 2.6 | – |
| 1: scaled, KL 0.03 | 0.0 % | 0 / 0 / 0 | never | 0 of 3 |
| 2: scaled, floor 0.2 | 0.0 % | 0 / 0 / 0 | never | 0 of 3 |
| 3: scaled, floor 0.2 and KL 0.03 | 0.0 % | 0 / 0 / 0 | never | 0 of 3 |
| 4: unscaled, KL 0.03 | 20.5 % | 3.5 / 3.0 / 55.0 | – / – / 8.6 | 1 of 3 |
| 5: unscaled, floor 0.2 | 66.2 % | 60.0 / 69.5 / 69.0 | 8.3 / 2.2 / 1.6 | 3 of 3 |
| **6: unscaled, floor 0.2 and KL 0.03** | **74.0 %** | 73.5 / 74.0 / 74.5 | 1.9 / 1.9 / 1.9 | 3 of 3 |
| 7: unscaled, only reward normalised | 17.0 % | 39.0 / 1.5 / 10.5 | never | 0 of 3 |

- **Configuration 6 wins** and proceeds to confirmation (71.8 % was required). It matches the reference in validation (74.0 % against 73.8 %) and learns earlier and more evenly: it exceeds 50 % at 1.9 million steps in all three repetitions (the reference, between 2.6 and 3.2).
- **Normalising only the reward breaks training** (configuration 7, 17 %). Both corrections are needed together: the exploration floor alone stays at 66 % and the adaptive step alone at 20 %.
- **With scaled inputs none learns** (0 % in all 9 repetitions), neither with the floor nor with the adaptive step.
- **Why scaling fails** (measured locally, 30,000 environment steps): the declared bounds are much wider than what the manoeuvre covers. Dividing by them shrinks the positions 15 times (x, y) and 20 times (distance to goal), and at the same time doubles the 7 known parameters. The network sees positions 30–40 times smaller relative to the rest, in a task that requires 0.30 m precision. The failure lies in the design of the variant (scaling by bounds), not in input normalisation in general: normalisation with the measured mean and spread remains untested.
- **Confirmation launched** (CESGA, 10 repetitions each): `E_pert_win` (job 12032517) and `E_pert_win_batch` (12032519), with their exams chained. `E_pert_win_batch` is also the first clean test of "4 times more data", because `E_pert_batch` had scaled inputs.

### Confirmation result for the winner (25 Nov, night; `analyse.py`)

`E_pert_win` (configuration 6, 10 repetitions) on `eval_set_v2`, feasible manoeuvres completed:

| Perturbations | `E_pert_val` (reference) | `E_pert_win` | Difference (Welch p) |
|---|---|---|---|
| None | 56.9 ± 14.3 % (21–73 %) | 59.0 ± 7.3 % (46–71 %) | +2.1 (0.69) |
| **Medium (criterion)** | 56.7 ± 14.2 % (20–71 %) | **60.5 ± 5.7 %** (51–70 %) | +3.8 (0.45) |
| Maximum | 53.3 ± 13.8 % (17–67 %) | 56.7 ± 6.3 % (45–65 %) | +3.4 (0.50) |

- **"Raises the ceiling": no.** +3.8 points, not significant (5 with p < 0.05 were required).
- **"Is more reliable": yes, according to the fixed criterion.** Spread 5.7 against 14.2 (less than half) and worst repetition 51 % (minimum 40 %). All 10 repetitions finish the curriculum.
- **Caution about that "yes":** the whole difference comes from the reference repetition that did not learn (20 %). Without it, the reference is 60.8 ± 6.3 % and `E_pert_win` is −0.3 points behind (p = 0.92). With 10 repetitions, 0 failed against 1 is not a demonstrated difference.
- **By family it is the same policy:** in range 74.7 ± 2.8 % (reference without no. 9: 73.9 ± 2.7), dynamics out of range 63.9 ± 4.1 (64.3 ± 2.7), geometry out of range 58.8 ± 11.3 (59.9 ± 13.7), both out 47.8 ± 9.2 (48.9 ± 13.4). The lottery on unseen geometry is unchanged (43 % to 81 % depending on the repetition).
- **It collides somewhat less** (38.2 % against 41.8 %) and steers more abruptly (2.04 against 1.32 °/step).
- **With the same data, configuration 6 does not raise a single policy's ceiling.** It contributes leaving no repetition unlearned and learning earlier (50 % validation at 1.9 million steps instead of 2.6–3.2). With 4 times more data it does raise it: next section.

### Confirmation result with 4 times more data (26 Nov, early morning; `analyse.py`)

`E_pert_win_batch`: configuration 6 with 32 simulators, minibatches of 1,024 and 40 million steps (the same number of updates). 10 repetitions on `eval_set_v2`, feasible manoeuvres completed:

| Perturbations | `E_pert_val` (reference) | `E_pert_win` | `E_pert_win_batch` | Against the reference (p) | Against `E_pert_win` (p) |
|---|---|---|---|---|---|
| None | 56.9 ± 14.3 % | 59.0 ± 7.3 % | 69.1 ± 5.3 % (62–79 %) | +12.2 (0.027) | +10.1 (0.003) |
| **Medium (criterion)** | 56.7 ± 14.2 % | 60.5 ± 5.7 % | **70.3 ± 4.4 %** (65–80 %) | **+13.6 (0.015)** | +9.8 (< 0.001) |
| Maximum | 53.3 ± 13.8 % | 56.7 ± 6.3 % | 64.8 ± 4.2 % (59–72 %) | +11.5 (0.029) | +8.1 (0.004) |

- **"Raises the ceiling": yes.** +13.6 points with p = 0.015 (5 with p < 0.05 were required). Interquartile mean 69.3 % [67.6, 72.9] against 58.7 % [50.3, 64.5].
- **"Is more reliable": yes.** Spread 4.4 against 14.2 and worst repetition 65 %. All 10 repetitions finish the curriculum.
- **It does not depend on the reference's failed repetition:** without it, +9.5 points (p = 0.002). Against `E_pert_win`, which is the same recipe with only the amount of data changed, +9.8 (p = 0.0005).
- **Multiple comparisons:** 9 variants have been examined against the reference. The p = 0.015 would not survive a Bonferroni correction (0.05 / 9 = 0.0056); the comparison with `E_pert_win` (p = 0.0005) and the one without the failed repetition (p = 0.002) do.
- **It collides less:** 26.7 % of the scenarios against 41.8 % (p = 0.009) and 38.2 % for `E_pert_win`. It runs out of time somewhat more (9.7 % against 7.1 %).
- **It improves in every family** (`base`, mean ± deviation across repetitions):

  | Family | `E_pert_val` | `E_pert_win` | `E_pert_win_batch` | Against the reference (p) |
  |---|---|---|---|---|
  | In range (`id`) | 68.6 ± 16.9 % | 74.7 ± 2.8 % | **86.1 ± 3.2 %** | +17.5 (0.010) |
  | Dynamics out of range | 59.5 ± 15.6 % | 63.9 ± 4.1 % | 72.5 ± 6.5 % | +13.1 (0.031) |
  | Geometry out of range | 55.4 ± 19.2 % | 58.8 ± 11.3 % | 68.8 ± 8.9 % (55–82 %) | +13.4 (0.067) |
  | Both out | 44.8 ± 18.2 % | 47.8 ± 9.2 % | 56.1 ± 7.4 % | +11.3 (0.093) |
  | Edge cases | 40.4 ± 6.0 % | 42.8 ± 7.1 % | 54.2 ± 10.2 % | +13.8 (0.002) |

  The spread with unseen geometry drops, but is still the largest (55–82 % depending on the repetition).
- **By segments of the reference manoeuvre** (`E_pert_win` → `E_pert_win_batch`): 1 segment, 63.1 → 72.0 %; 2 segments, 4.4 → 24.4 %; 3 segments, 71.3 → 81.3 %; 4 segments, 49.2 → 55.4 %; 5 segments, 10.8 → 27.2 %.
- **Validation no longer saturates at 74 %:** 85.2 ± 4.7 % (79.5–92.5 %), against 74.4 ± 2.9 % for `E_pert_win`. Correlation between validation and exam: 0.65.
- **It steers more abruptly:** 3.18 °/step against 1.32 for the reference and 2.04 for `E_pert_win`. It already rose with the new recipe and rises further with more data; the cause has not been investigated.
- **Cost:** 2.0 h on average with 33 cores (1.3–3.1 h depending on the node), about 65 core-hours per repetition; `E_pert_win`, 0.9 h with 9 cores, about 8.
- **What this result does not separate:** with 4 times more simulators and 4 times larger minibatches, both the amount of data per update and the total amount seen change at once. Neither the 40-million-step control with 8 simulators (4 times more updates) nor the unnormalised reference with 4 times more data has been trained.
- **What is adopted:** by the rule ("the cheapest variant meeting *raises the ceiling*"), `E_pert_win_batch` is the training recipe for the following lines of work.
- **Answer to the part A question:** part of a single policy's ceiling came from how it was trained. With normalised reward, sustained exploration, adaptive step and 4 times more data it goes from 56.7 % to 70.3 %. The hyperparameters without more data are not enough (+3.8), and nor is more data with scaled inputs (`E_pert_batch`, 35 %).
- **In context:** the planner completes 93.5 % and collides in 0.2 %; the distilled one, 73.0 % and collides in 3.2 %. A single policy with the new recipe completes 70.3 %, but collides in 26.7 %.
- **What remains open** (not launched):
  - Whether even more data keeps raising it. The rule in "What comes next" required more data to help, and this holds in its clean version (`E_pert_win_batch` against `E_pert_win`): the batched training environment on `BatchSim` is justified.
  - Whether better policies improve the planner. Those of `E_pert_win_batch` have the usual network and inputs, so `Actors` (experiment 10) can load them unchanged. Not tested.

### Result of the original variants and of the amendment (25 Nov, night; `analyse.py`)

Feasible manoeuvres completed on `eval_set_v2` with medium perturbations, 10 repetitions:

| Condition | Completed (mean ± sd) | Min–max | Against the reference (p) | Collisions | Curriculum finished | Raises the ceiling | More reliable |
|---|---|---|---|---|---|---|---|
| `E_pert_val` (reference) | 56.7 ± 14.2 % | 20–71 % | – | 41.8 % | – | – | – |
| `E_pert_norm` | 0.0 ± 0.1 % | 0–0 % | −56.7 (< 0.001) | 93.7 % | 0 of 10 | no | no |
| `E_pert_norm_kl` | 0.1 ± 0.2 % | 0–0 % | −56.6 (< 0.001) | 94.5 % | 0 of 10 | no | no |
| `E_pert_norm_ln` | 0.4 ± 0.5 % | 0–2 % | −56.3 (< 0.001) | 82.6 % | 0 of 10 | no | no |
| `E_pert_norm_ln_kl` | 0.1 ± 0.2 % | 0–1 % | −56.6 (< 0.001) | 94.8 % | 0 of 10 | no | no |
| `E_pert_batch` | 35.3 ± 10.0 % | 18–50 % | −21.4 (0.001) | 62.8 % | 6 of 10 | no | no |
| `E_pert_batch_wide` | 0.2 ± 0.3 % | 0–1 % | −56.5 (< 0.001) | 95.5 % | 0 of 10 | no | no |
| `E_pert_batch_wide_kl` | 45.1 ± 2.6 % | 41–48 % | −11.6 (0.030) | 48.0 % | 10 of 10 | no | yes (see below) |

- **None of the seven raises the ceiling.** All have inputs scaled by their bounds, which is what the search identified as the cause.
- **That is why these variants do not answer the question** of whether LayerNorm or more data helps: what they measure is the damage done by scaling. `E_pert_batch` partly compensates with 4 times more data (35 %), but remains 21 points below.
- **`E_pert_batch_wide` does not learn** (0.2 %; validation 0.7 %): no repetition gets beyond 50–65 % of the curriculum, not even with the extension to 60 million steps.
- **`E_pert_batch_wide_kl` meets "is more reliable" to the letter, but performs worse.** Spread 2.6 against 14.2 and worst repetition 41 %, with 11.6 fewer points on average (p = 0.030). The "more reliable" rule did not require not getting worse; that was an oversight when writing it. It is not adopted: `E_pert_win` also meets it, is 4 times cheaper and does not lose.
- **Where `E_pert_batch_wide_kl` loses: only in unseen vineyards.** Validation 71.2 ± 3.3 % (reference, ~74 %). In the exam, by family (`base`, 10 repetitions):

  | Family | `E_pert_val` | `E_pert_win` | `E_pert_batch_wide_kl` |
  |---|---|---|---|
  | In range (`id`) | 68.6 ± 16.9 % | 74.7 ± 2.8 % | 73.4 ± 3.6 % |
  | Dynamics out of range | 59.5 ± 15.6 % | 63.9 ± 4.1 % | 60.2 ± 4.6 % |
  | Geometry out of range | 55.4 ± 19.2 % | 58.8 ± 11.3 % | **26.1 ± 2.9 %** |
  | Both out | 44.8 ± 18.2 % | 47.8 ± 9.2 % | **18.7 ± 3.1 %** |
  | Edge cases | 40.4 ± 6.0 % | 42.8 ± 7.1 % | 34.2 ± 5.4 % |

  It learns what it was trained on like the others, and with unseen geometry all 10 repetitions stay at 22–30 % (−29 points, p < 0.001). It changes three things at once (scaled inputs, LayerNorm and wide network), so it is not possible to say which one causes it.
- Without perturbations and with maximum ones the picture is the same (full table with `analyse.py`).

### Reference already measured (25 Nov, locally)

`E_pert_val` on `eval_set_v2`, 10 repetitions: **56.7 ± 14.2 %** with medium perturbations (from 20 % to 71 % depending on the repetition; interquartile mean 58.7 %), 56.9 ± 14.3 % without perturbations and 53.3 ± 13.8 % with maximum ones. It collides in 42–44 % of the scenarios. One of the 10 repetitions did not learn the manoeuvre (20 %).

With that spread, "raises the ceiling" in practice requires about 10 points of improvement, unless the variant is also much more regular.

**Where the spread comes from (25 Nov, night; reference only, already examined).** Feasible manoeuvres completed by exam scenario family, repetition by repetition (medium perturbations):

| Repetition | Validation | In range (118) | Dynamics out of range (114) | Geometry out of range (120) | Both out (119) | Edge case (50) | Total (541) |
|---|---|---|---|---|---|---|---|
| 0 | 74.0 | 70.3 | 59.6 | 50.0 | 37.0 | 34.0 | 53.4 |
| 1 | 73.0 | 76.3 | 64.0 | 52.5 | 47.1 | 46.0 | 60.1 |
| 2 | 74.5 | 73.7 | 64.9 | **81.7** | **73.9** | 40.0 | 70.4 |
| 3 | 74.0 | 70.3 | 65.8 | 50.8 | 39.5 | 30.0 | 54.9 |
| 4 | 72.5 | 75.4 | 62.3 | **84.2** | **69.7** | 42.0 | 70.6 |
| 5 | 75.5 | 78.0 | 69.3 | 57.5 | 44.5 | 48.0 | 62.3 |
| 6 | 73.0 | 75.4 | 62.3 | 59.2 | 42.0 | 42.0 | 59.5 |
| 7 | 75.5 | 74.6 | 65.8 | 57.5 | 44.5 | 48.0 | 60.8 |
| 8 | 72.0 | 71.2 | 64.9 | 45.8 | 42.0 | 36.0 | 54.7 |
| 9 (did not learn) | 19.5 | 21.2 | 15.8 | 15.0 | 7.6 | 38.0 | 20.1 |
| **Mean ± sd without no. 9** | | 73.9 ± 2.7 | 64.3 ± 2.7 | 59.9 ± 13.7 | 48.9 ± 13.4 | 40.7 ± 6.3 | 60.8 ± 6.3 |

- **In range and with dynamics out of range, all repetitions perform the same** (± 2.7 points). In range it matches the validation (74 %).
- **The spread lies in the geometry out of range:** two repetitions (2 and 4) complete 82–84 %; the other seven, 46–59 %. The same when the dynamics also change (70–74 % against 37–47 %).
- **Validation does not see it:** without repetition 9, its correlation with the exam is 0.1. It tells whether training has worked, not which policy generalises best.
- **Consequence for the search:** choosing hyperparameters with this validation can only find recipes that learn equally well or earlier, not ones that generalise better. A **development set** with the exam's distribution and different scenarios is needed.
- **Generated:** `data/eval/dev_set_v2.json`, like the exam (`scripts/build_eval_set.py --n 120 --n-edge 100 --n-nominal 20 --mirror-frac 0.5`) with another seed (2028 instead of 2027). 600 scenarios, 537 feasible (the exam, 541) and none shared with the exam. Not yet used for anything: how to use it (choosing `best_model`, choosing hyperparameters) will be fixed before looking at a single result with it.
- Almost no repetition completes the 5-segment manoeuvres (10 ± 4 % of 36).
- The table does not show the 20 nominal scenarios (70–100 % depending on the repetition).

## Part B · Imagining without learned policies

**Question.** How much of the 94–97 % is due to the learned policies and how much to imagining with the identified vehicle?

**What is built** (`no_policies.py`, exam model `no_policies`). The planner of experiment 10 with a **classical** pool instead of networks. No learned network.

- **What it shares with the best model:** the particle filter, imagining each candidate to the end with the most likely vehicle and 4 filter samples, the same score (success > unfinished > collision), the option to stop, deciding every 0.5 s, lazy mode and the correction learned while driving.
- **The candidates:** the tracker of `experiments/07_benchmark/classical.py` on Hybrid A* plans computed from where the vehicle is and with the vehicle identified by the filter: three with minimum clearance of 0, 0.10 and 0.20 m (up to 5 segments) and one forward-only (bulb turn).
- **Replanning acts as "back up and retry":** when the best option is to stop and the vehicle is already stopped, it replans from there. Hybrid A* decides whether to reverse.
- **Two numbers fixed in advance, not tuned:** at most 6 replans per episode and 2 s between two. The tracker gains are those of 5 November (training library).
- **Change relative to the first draft of this README** (before examining anything): it was plans with 1, 3 and 5 segments for each clearance (9 plans). They were reduced to 4 because each Hybrid A* plan takes tens of seconds.

**Criterion (fixed on 25 Nov 2026).** On `eval_set_v2`, conditions `base` and `both`, against the eighth round:

- within **3 points or less** in both: the learned policies are not needed for the result. What the work contributes is imagining and identifying;
- **10 points or more** behind in either: the learned pool is justified;
- in between: they contribute, but less than it seemed.

The time per decision is also reported, and separately that of Hybrid A*.

**Status (25 Nov):** written and tested (`tests/test_policy_free_planner.py`: the tracker gives the same command as the classical one step by step, and the planner completes a scenario). The exam was run on the cluster (`cluster/tasks/foundations_nopol.txt`); result in the next section.

**Local check before launching** (40 scenarios of `eval_set_v2`, one in every 15, medium perturbations; not the exam):

| | Completed (39 feasible) | Collisions (40) | Out of time |
|---|---|---|---|
| Planner without policies | 29 | 0 | 11 |
| Eighth round | 34 | 0 | 6 |
| Classical (mean vehicle) | 19 | 13 | 8 |

- It behaves as expected: it inherits "not colliding" from imagining with the identified vehicle. Its 10 failures are staying stopped after exhausting the replans, almost all in the edge cases.
- **It is very expensive:** Hybrid A* spends a median of 157 s per episode (mean 700 s, with one episode of 104 minutes) on the loaded laptop. The full exam only fits on the cluster.
- The classical one gives exactly the same 40 episodes before and after splitting its tracker into `tracker_command`.
- Conditions `base` and `both` (those of the criterion) and `level0` and `level1` were launched on the cluster. `sensors`, `held_out` and the GPS ones are not launched because of cost, unless needed.

### Exam result (25 Nov, night; `analyse_no_policies.py`)

`eval_set_v2`, 600 scenarios (541 feasible), the same for all three. Feasible manoeuvres completed and, in brackets, scenarios with a collision:

| Condition | Classical (mean vehicle) | Without policies | Eighth round | Without policies vs eighth | Only eighth succeeds / only without policies |
|---|---|---|---|---|---|
| No perturbations (`level0`) | 50.6 % (44.8 %) | 73.9 % (0.2 %) | 96.9 % (0.0 %) | −22.9 | 125 / 1 |
| Medium perturbations (`base`) | 43.4 % (46.7 %) | **62.5 %** (0.0 %) | 93.5 % (0.2 %) | **−31.1** | 171 / 3 |
| Maximum perturbations (`level1`) | 35.1 % (48.5 %) | 50.3 % (0.0 %) | 89.6 % (0.0 %) | −39.4 | 214 / 1 |
| Noise and unknown dynamics (`both`) | 42.0 % (48.5 %) | **52.1 %** (1.7 %) | 91.3 % (1.2 %) | **−39.2** | 213 / 1 |

All differences with the eighth round have p < 10⁻³⁵ (exact McNemar).

**Criterion: the learned pool is justified.** Without policies it is 31.1 points behind in `base` and 39.2 in `both`; the threshold was 10.

**What each piece contributes** (medium perturbations; approximate split, because the planner without policies also replans):

- **Imagining with the identified vehicle and being able to stop:** from 43.4 % to 62.5 % (+19 points) and, above all, from colliding in 46.7 % of the scenarios to colliding in none. Without a single network.
- **The learned policies as candidates:** from 62.5 % to 93.5 % (+31 points).

**How it fails without policies** (`base`, 203 failures):

- **All are running out of time, none a collision.** In 160 it exhausted the 6 replans; it spends 70 % of the episode stopped and ends a median of 3.0 m from the goal.
- **It fails in manoeuvres with reversing:**

  | Segments of the reference manoeuvre | Scenarios | Without policies | Eighth round |
  |---|---|---|---|
  | 1 (forward only) | 303 | 82.8 % | 98.3 % |
  | 2 | 9 | 33.3 % | 88.9 % |
  | 3 | 167 | 49.7 % | 92.8 % |
  | 4 | 26 | 3.8 % | 76.9 % |
  | 5 | 36 | 0.0 % | 69.4 % |

- **By family:** 71.2 % in range (94.1 % for the eighth), 81.7 % with geometry out of range (99.2 %), 51.8 % with dynamics out of range (92.1 %) and 10.0 % in the edge cases (76.0 %).
- **Reading:** when imagining the tracker on a Hybrid A* path with the true vehicle (delays, 1 s gear change), almost no path with several manoeuvres arrives without grazing, and the planner prefers to stop. The learned policies do know how to manoeuvre with those delays.

**Cost.** 4.4 s on average per decision (counting Hybrid A*, 393 s per episode) and 2.9 replans per episode, on one CESGA core. The eighth round decides in 210–300 ms. It does not fit in the 500 ms available.

**Scope of the verdict.** It holds for this classical pool: the tracker of experiment 07 on 4 Hybrid A* paths, with 6 replans. It does not show that no classical pool can come close: a tracker that anticipates the delays or a classical MPPI around the path could narrow the gap in multi-segment manoeuvres. Not tested.

## Part C · An exam we did not write ourselves

- **C1 (cheap):** sensors with errors like those of a real GPS, on top of the usual noise (`GpsError` in `src/headland_rl/envs/held_out.py`, `--gps-level` in the exam). Level 1, provisional and without Twizy measurements:
  - a 3 cm position error that lasts about 20 s instead of changing at every step;
  - a jump of about 10 cm for 3 s, once per minute on average;
  - position and heading arrive with a 0.1 s delay.

  Neither the filter nor the internal simulator knows anything about this. New exam conditions: `gps` (with sensor noise), `gps_both` (plus unknown dynamics) and `gps2` (double).

  **Criterion (fixed on 25 Nov 2026):** the result "holds" if the best model (eighth round) loses less than 5 points in `gps` against `sensors` and in `gps_both` against `both`, and collides in less than 2 % of the scenarios.
- **C2:** public parking benchmarks (Tactics2D/DLP from HOPE, ParkBench). They require the policy to receive the goal and the obstacles seen from the vehicle: goes with line 5.
- **C3:** real logs, when the Twizy work is resumed (experiments 05 and 06).

**Result of C1 (25 Nov; `analyse_gps.py`).** Feasible manoeuvres completed and, in brackets, scenarios with a collision; each condition is compared scenario by scenario with its reference (McNemar):

| Model | `sensors` | `gps` | `gps2` | `both` | `gps_both` |
|---|---|---|---|---|---|
| Eighth round | 92.4 % (1.0 %) | 90.8 % (2.8 %); loses 16, gains 7, p = 0.09 | 82.8 % (7.8 %); 59 / 7 | 91.3 % (1.2 %) | 86.3 % (5.2 %); 34 / 7, p = 2.5·10⁻⁵ |
| F_pert (repetition 0) | 69.9 % (33.0 %) | 64.9 % (37.3 %); 39 / 12 | 59.7 % (42.0 %) | 66.9 % (34.8 %) | 62.5 % (39.3 %); 36 / 12 |
| Classical | 43.3 % (46.7 %) | 42.3 % (47.7 %); 64 / 59 | 37.5 % (50.0 %) | 42.0 % (48.5 %) | 36.6 % (52.3 %); 85 / 56 |

- **Criterion: not met.** In `gps` it loses 1.7 points but collides in 2.8 % (limit, 2 %); in `gps_both` it loses 5.0 points and collides in 5.2 %.
- Of the 17 collisions in `gps`, 11 are against a row, 4 on the side and 2 at the top. What loses most is the out-of-range vehicles (9 of the 16 scenarios lost).
- The time per decision does not change (about 295 ms).
- The planner without policies with GPS (part B) is missing. C2 and C3, not started.

## Usage

```bash
# one repetition locally (short test)
uv run python scripts/train.py --config configs/train_E_pert_norm.yaml --seed 0 --timesteps 200000
# on CESGA, everything at once (training runs, their exams when finished, part B and part C1):
#   ssh ft3 'cd $STORE/HeadlandRL && bash experiments/14_foundations/launch.sh'      (A, E = amendment, B, C)
# or step by step, by hand. The four original variants, 10 repetitions each:
for C in E_pert_norm E_pert_norm_ln; do sbatch --array=0-9 --export=ALL,COND=$C,NO_EXAM=1 cluster/train.sbatch; done
for C in E_pert_batch E_pert_batch_wide; do sbatch --array=0-9 --cpus-per-task=33 --mem=24G --export=ALL,COND=$C,NO_EXAM=1,N_ENVS=32 cluster/train.sbatch; done
# exam of the trained repetitions (skips what is already done)
sbatch --array=0-6 --export=ALL,TASKS=cluster/tasks/foundations_exam.txt cluster/task_batch.sbatch
# table and criterion
uv run python experiments/14_foundations/analyse.py
# hyperparameter search: 7 configurations x 3 repetitions, and choose with validation
for K in 1 2 3 4 5 6 7; do sbatch --job-name=E_busq_$K --array=0-2 --export=ALL,COND=E_busq_$K,NO_EXAM=1 cluster/train.sbatch; done
uv run python experiments/14_foundations/choose.py
# part B: the planner without policies in the 6 conditions of the new exam (base and both, those of the criterion)
sbatch --array=0-5 --export=ALL,TASKS=cluster/tasks/foundations_nopol.txt cluster/task_batch.sbatch
uv run python experiments/11_robustness/analyse.py   # table; the eighth round is in runs/robustness/round8
```
