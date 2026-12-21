# Experiment 33 · Teaching the world model to stop in infeasible manoeuvres

**Question:** the model of experiment 31 (three world models with memory, trained with sensor noise) is the one that completes most manoeuvres, but when the manoeuvre is infeasible it attempts it and crashes more than the others. With those same three models, without training anything, can a better stopping rule than the current one be written, paying the same in completed manoeuvres?

**Background.** It is the weak point left by experiment 31 when it was confirmed (9 Dec 2026). Requested that day with "Yes, prepare it".

## What is known before starting

Crashes in the infeasible manoeuvres on `eval_set_v10` (without noise / with noise): `ss10_cal` 27.5 / 19.0 %; `cp10_v4a` (experiment 27) 18.3 / 7.7 %; `round8` 10.6 / 5.6 %.

Looked at on 9 Dec with the development exams already available (`dev_set_v2`; it is not a test, it serves for design):

- **The score separates as well as in the previous models.** The score is what the three models expect to gain with the command they choose. It ranks feasible against infeasible well at the start (0.86 out of 1; `mm10` 0.84 and `cp10` 0.90) and completed manoeuvres against crashes (0.90; 0.89 and 0.86). The information is there; what fails is how it is used.
- **Why the current rule fails.** The rule abandons when the score drops below a threshold, and the threshold is set where only 1.4 % of the completed manoeuvres are lost. In these models, long manoeuvres that end well pass through very low scores: the 5 % with the lowest minimum score last a median of 38 s and 5 segments (the rest, 23 s and 3 segments). So as not to lose them, the threshold drops to −26.6 (in experiment 29 it was −4.6) and below it there is almost nothing left to stop.
- **Simply raising the threshold does not work.** Counted on the exam without a rule: to avoid 70 % of the crashes in infeasible manoeuvres, 5 % of the completed manoeuvres would have to be lost. With that it would no longer replace the filter model.
- **A better signal is needed, not another threshold.** Two candidates coming from the same models:
  - **that the low score persists:** a long manoeuvre may pass through a low score for a moment; perhaps in an infeasible one it stays down;
  - **the imagined crash:** the models already imagine 5 seconds to compute the score. In that imagination they also predict whether the episode ends and with what reward: a crash subtracts 10 and arriving adds 100. Until now that information only entered mixed into the score. Whether it is right has never been measured.
- **Any rule can be counted without driving again.** Until the rule stops it, the vehicle does exactly the same as without a rule. Verified with `ss10` and `ss10_cal` on `dev_set_v2` (3 000 episodes in five conditions): with the score recorded from the exam without a rule, it correctly predicts in every case which episodes the rule stops and which it does not, and those it does not stop end the same.
  - **The lost manoeuvres are counted exactly:** 19 predicted and 19 actual without noise; 8 and 8 with noise.
  - **The avoided crashes are slightly over-counted:** when abandoning, the vehicle takes time to brake and sometimes crashes anyway. Without noise, 4 of the 52 stopped episodes (predicted 69 crashes, actual 73); with noise, none.

## What is built (fixed on 9 Dec 2026, before launching)

Nothing is trained. The models are the three in `runs/latent31/seed_*`, together as in `ss10` (imagine 5 s, score of the most pessimistic).

**What is new in the code** (`experiments/21_latent/stop_rule.py`, `latent.py`, `tdmpc.py`):

| Option | What it does |
|---|---|
| `veto=u`, `abort=u` | the usual: does not set off if the initial score is below u; abandons if it later drops below u |
| `persists=k` | abandons only if the score has been below for k consecutive decisions (one decision every 0.5 s) |
| `collision=m` | stops if at least m of the 3 models imagine that the chosen command ends in a crash within the next 5 s |
| `crash_k=k` | the above, for k consecutive decisions |
| `trace=1` | saves the score and the imagined crashes of each decision, to count rules without driving again |

Without those options everything behaves as before.

**Steps:**

1. **Record.** `ss10` is driven without a rule and with `trace=1` (`ss10t`) on `mj1`, `mj2` and `mj1s` over two development sets:
   - `dev_set_v2` (600 scenarios, 63 infeasible);
   - `dev_edge_v1` (800 scenarios in the difficult corner, 425 infeasible; generated on 28 Nov for experiment 17, never used with world models).
   In total 4 200 episodes, 1 464 of them infeasible.
2. **Choose the rule** with those traces (`choose.py`), with no further intervention:
   - **Grid:** do not set off below −15 to 12 (or never); abandon below −45 to 5 (or never), with 1, 2, 4 or 6 consecutive decisions; imagined crash by 1, 2 or 3 models over 1, 2 or 4 decisions (or not using it). About 60 000 rules.
   - **Budget:** the rule cannot cost more completed manoeuvres than the current one on `dev_set_v2`: **19 of 1 074 without noise and 8 of 537 with noise** (what `ss10_cal` loses relative to `ss10`).
   - **The one chosen** is the one leaving the fewest crashes in the infeasible episodes of everything recorded. Tie-breaks: fewer crashes in the feasible ones, fewer lost manoeuvres and, then, the simplest rule (score only; persistent score; imagined crash only; both).
3. **Drive with the chosen rule** (`ss10_r`) on the two development sets, to see how far reality is from the count.
4. **If it is a candidate, confirm once** on a new exam.

| Name | What it is |
|---|---|
| `ss10t` | the 3 models without a rule, recording the trace |
| `ss10_r` | the 3 models with the chosen rule |
| `ss10_cal` | the 3 models with the current rule (experiment 31): does not set off below −6.54, abandons below −26.62 |
| `cp10_v4a` | the filter model of experiment 27 (does not set off below 4, abandons below −10) |
| `round8` | the adopted model |

## Rules (fixed on 9 Dec 2026, before launching)

- **How it is measured:** as in experiment 31. Two blocks, without noise (`mj1` and `mj2` pooled) and with noise (`mj1s`), scenario by scenario (exact McNemar).
- **"Replaces"** (as in experiments 29 and 31): does not complete fewer with p < 0.05, is not more than 2 points below and does not crash more with p < 0.05.
- **Candidate** (with `ss10_r` actually driven in development). Both must hold:
  - **a)** `ss10_r` replaces `cp10_v4a` on `dev_set_v2`, in both blocks;
  - **b)** `ss10_r` crashes in fewer infeasible episodes than `ss10_cal` with p < 0.05, pooling `dev_set_v2` and `dev_edge_v1` and the three conditions.
- **Confirmation:** once only, on `eval_set_v11` (seed 2038, 1 200 scenarios), with `ss10_r`, `ss10_cal`, `cp10_v4a` and `round8` on `mj1`, `mj2` and `mj1s`. **The same two conditions decide:**
  - **a)** `ss10_r` replaces `cp10_v4a` in both blocks;
  - **b)** `ss10_r` crashes in fewer infeasible episodes than `ss10_cal` with p < 0.05, the three conditions pooled.
- **Also reported** (not deciding):
  - crashes in infeasible manoeuvres against `cp10_v4a` and against `round8`, per block. It is what would need to be matched to consider adopting this model;
  - `ss10_r` against `round8` in completed manoeuvres and crashes;
  - how often it does not set off or abandons, in feasible and infeasible, and how many of the stopped episodes crash anyway while braking;
  - the best rule of each family and what would be gained paying half, double or triple (to discuss the safety criterion with the supervisors);
  - how well the imagined crash is right on its own;
  - the rule chosen with half of the scenarios, counted on the other half;
  - `mj0`, double noise (`mj1s2`) and the breakdown by scenario type.
- **If there is no candidate,** the conclusion is that with these models' signals one cannot stop better at this price, and what remains is training while seeing infeasible manoeuvres (the recipe of experiment 28, now with memory and noise). `eval_set_v11` is not touched. **There are no further batches.**
- **Adoption:** even if it is confirmed, `round8` remains the adopted model while none of this is measured outside MuJoCo.
- **Prediction, written beforehand:** the low score persisting will help little, because long manoeuvres spend several seconds with a low score. The imagined crash is the unknown. Most likely a partial improvement: fewer crashes in infeasible manoeuvres than `ss10_cal`, without reaching those of `round8`.

## Caveats (written before launching)

- **The rule is chosen among 60 000 with the same data it is counted on:** it will be favoured. That is why the new exam decides, and the half-and-half count is given.
- **The price is set by hand:** "the same as the current rule costs". How many manoeuvres avoiding a crash is worth is the safety criterion still pending with the supervisors; that is why the whole curve is given.
- **`dev_edge_v1` consists of scenarios of the same type as the difficult ones of the exam** (same corner of the ranges, different seed). The thresholds are tuned with that type of scenario in view; those of `cp10_v4a` were also chosen looking at `dev_set_v2`.
- **`dev_set_v2` has already been used many times** with these models, and the design of this experiment comes from looking at it.
- **The count on traces credits as avoided some crashes that happen anyway while braking** (4 of 52 with the current rule). Step 3 measures it.
- **Stopping means standing still where it is.** In an infeasible manoeuvre, stopping halfway does not solve the farmer's problem; it only avoids the impact.
- **The noise is white** and **only MuJoCo**, as in experiment 31.
- **The models had a break in their training** (file quota); they are the same as in experiment 31.
- **Cost:** only exams, minutes of compute each; `round8` on `dev_edge_v1` and on the new exam, about 15 minutes per condition.

## Step 2: the chosen rule (9 Dec 2026, written before driving it)

Everything in this section is **counted on the traces**, not driven. Traces: 4 200 episodes, 1 464 infeasible; without a rule, 459 of them crash.

**Chosen rule:** `veto=-12:abort=-42:collision=2:crash_k=2`. It stops if 2 of the 3 models imagine a crash for 2 consecutive decisions (1 second). The two score thresholds are so low that they hardly act: what decides is the imagined crash.

| Rule (the best of each family within budget) | Crashes in infeasible | Crashes in feasible | Completed lost |
|---|---|---|---|
| no rule | 459 | 88 | 0 |
| the current one (`ss10_cal`) | 341 | 72 | 42 |
| score only (`veto=-1`) | 232 | 86 | 41 |
| persistent score (`veto=-1:abort=-45:persists=4`) | 230 | 86 | 41 |
| imagined crash only (`veto=-12:collision=2:crash_k=2`) | 69 | 74 | 54 |
| **both (chosen)** | **69** | **73** | **56** |

- **What comes out:** the imagined crash leaves 69 crashes in infeasible manoeuvres where the current rule leaves 341. The low score persisting adds nothing (230 against 232), as the prediction said.
- **"Both" wins on the tie-break** (one crash fewer in feasible); in practice it is the imagined-crash-only rule.
- **The budget only binds on `dev_set_v2`,** and there it holds: it loses 19 completed without noise and 7 with noise (the current one, 19 and 8). **On `dev_edge_v1` it costs twice as much as the current one:** 30 completed lost against 15 (without noise it completes 86.8 % against 88.8 %).
- **How much is gained paying more or less** (crashes in infeasible for the best rule): nothing, 440; half, 197; the same, 69; one and a half times, 47; double, 33; triple, 14.
- **Half and half:** the rule chosen only with the even-numbered scenarios (`veto=-15:abort=-39:collision=2:crash_k=2`) leaves 35 crashes in infeasible out of 225 on the odd-numbered ones; the one chosen with everything, 34. There is no sign that the choice is overfitted to these scenarios.
- **The imagined crash on its own** separates crashes from completed manoeuvres better than the score (0.91 against 0.89 out of 1). In the crashes it warns of, the first warning arrives a median of 12.5 s ahead (2 s or less in 1 of every 10).

**A new caveat, seen in the traces.** "Infeasible" means that the classical planner finds no manoeuvre of 5 segments or fewer, not that none exists. Without a rule, these models **complete 40–47 % of the episodes labelled infeasible**, almost always with more than 5 segments (median 8 segments and 41 s); `round8`, 12–14 %. The chosen rule stops 765 infeasible episodes: 390 would have crashed, 173 would have ended well and 202 neither. What decides the experiment is crashes, and this does not change that, but the rule also cuts long manoeuvres that would have succeeded.

## Step 3: the chosen rule, actually driven in development (9 Dec 2026)

**It is a candidate: both conditions hold.** Written before seeing the new exam.

**a) It replaces `cp10_v4a` on `dev_set_v2`, in both blocks.**

| Block | `ss10_r` completes (crashes) | `cp10_v4a` | Difference | Verdict |
|---|---|---|---|---|
| without noise (1 074 feasible) | 91.1 % (4.2 %) | 91.8 % (6.1 %) | −0.7; p = 0.43; crashes less, p = 0.013 | replaces |
| with noise (537 feasible) | 93.1 % (2.7 %) | 93.3 % (3.0 %) | −0.2; p = 1 | replaces |

**b) It crashes in fewer infeasible episodes than `ss10_cal`:** 6.1 % against 23.5 % of the 1 464 infeasible episodes (7 scenarios where only the new one crashes, 261 where only the current one crashes; p < 0.001).

**Crashes in the infeasible episodes, by set and block:**

| | `ss10` no rule | `ss10_cal` | **`ss10_r`** | `cp10_v4a` | `round8` |
|---|---|---|---|---|---|
| `dev_set_v2`, without noise (126) | 39.7 % | 31.7 % | **11.1 %** | 22.2 % | 6.3 % |
| `dev_set_v2`, with noise (63) | 33.3 % | 27.0 % | **7.9 %** | 7.9 % | 4.8 % |
| `dev_edge_v1`, without noise (850) | 32.6 % | 23.8 % | **7.3 %** | 16.6 % | 8.6 % |
| `dev_edge_v1`, with noise (425) | 26.1 % | 20.0 % | **2.1 %** | 6.4 % | 3.8 % |

- **Against `cp10_v4a`:** fewer crashes in infeasible in three of the four cells (p < 0.01) and the same in the fourth.
- **Against `round8`:** no difference is significant in any cell (p between 0.23 and 0.63). On `dev_set_v2` it is above and on `dev_edge_v1` below.
- **Against `ss10_cal` in completed manoeuvres** (`dev_set_v2`): 91.1 against 91.1 % without noise and 93.1 against 92.9 % with noise. It costs the same, as the budget required.

**Driven against counted.**

- **Completed manoeuvres: the same as the count** in all four cells (91.1 and 93.1 % on `dev_set_v2`; 86.8 and 94.7 % on `dev_edge_v1`).
- **Crashes in infeasible: 90 driven against 69 counted.** The 21 difference are episodes the rule stops that crash while braking (21 of the 765 stopped infeasible ones). Counting also the feasible ones, 34 of 858 stopped crash while braking, 27 of them on `dev_edge_v1` without noise.
- **On `dev_edge_v1` without noise it completes fewer than the current rule** (86.8 against 88.8 %), as the count warned.

**How it stops.** Almost always it abandons mid-manoeuvre, not at the start: in infeasible ones it does not set off in 3–5 % and abandons in 37–50 %. `cp10_v4a` distributes it the other way round (does not set off in 19–22 %). In the feasible ones it abandons in 1.3–2.2 % on `dev_set_v2` and in 2.4–5.2 % on `dev_edge_v1`.

**Other conditions** (`dev_set_v2`): without changed physics (`mj0`), 93.3 % and 7.9 % crashes in infeasible; with double noise (`mj1s2`), 92.6 % and 11.1 % (`cp10_v4a`: 89.2 % and 14.3 %).

**Time per decision:** median 39 ms.

## Confirmation on `eval_set_v11` (9 Dec 2026)

**Confirmed: both conditions hold.** New exam, used once only: 1 200 scenarios, 1 060 feasible and 140 infeasible, on `mj1`, `mj2` and `mj1s`.

**a) `ss10_r` replaces `cp10_v4a` in both blocks.**

| Block | `ss10_r` completes (crashes) | `cp10_v4a` | Difference | Verdict |
|---|---|---|---|---|
| without noise (2 120 feasible) | 91.7 % (4.0 %) | 90.4 % (7.5 %) | +1.3; p = 0.034; crashes less, p < 0.001 | replaces |
| with noise (1 060 feasible) | 94.6 % (2.4 %) | 93.0 % (5.8 %) | +1.6; p = 0.033; crashes less, p < 0.001 | replaces (and beats) |

**b) `ss10_r` crashes in fewer infeasible episodes than `ss10_cal`:** 51 of 420 against 125 of 420 (12.1 against 29.8 %). Only the new one crashes in 2 scenarios; only the current one, in 76; p < 0.001.

**Crashes in the infeasible episodes:**

| | `ss10_cal` | **`ss10_r`** | `cp10_v4a` | `round8` |
|---|---|---|---|---|
| without noise (280) | 31.4 % | **13.6 %** | 23.2 % | 10.0 % |
| with noise (140) | 26.4 % | **9.3 %** | 17.9 % | 4.3 % |
| all pooled (420) | 29.8 % | **12.1 %** | 21.4 % | 8.1 % |

- **Against `cp10_v4a`:** fewer, in both blocks (p = 0.001 and p = 0.012).
- **Against `round8`:** above in both blocks, without the difference being significant (p = 0.22 and p = 0.17; all pooled, 45 scenarios against 28, p = 0.06). **It cannot be said to match it.**

**Everything else reported:**

- **It costs the same as the current rule:** it completes 91.7 against 91.9 % without noise and 94.6 against 94.2 % with noise (p = 0.46 and p = 0.39). Over all episodes it crashes less: 4.0 against 6.3 % and 2.4 against 4.2 %.
- **Against `round8` in completed manoeuvres:** 91.7 against 83.3 % without noise and 94.6 against 92.3 % with noise (it beats it in both blocks; p < 0.001 and p = 0.002). Crashes over all episodes: 4.0 against 8.0 % without noise and 2.4 against 2.6 % with noise.
- **How it stops:** in infeasible ones it does not set off in 2–3 % and abandons in 46–47 %. In feasible ones it abandons in 3.4 % without noise and in 1.3 % with noise.
- **Stopped episodes that crash anyway while braking:** 34 of 304 (32 of them without noise). Of the 207 stopped infeasible ones, 11.
- **The infeasible ones it completes:** 126 of 420 (30 %); `ss10_cal`, 149; `round8`, 47. The caveat of step 2 still stands: "infeasible" means "no manoeuvre of 5 segments or fewer".
- **By condition:** `mj1` 94.9 % (1.8 % crashes), `mj2` 88.5 % (6.3 %), `mj1s` 94.6 % (2.4 %).
- **Time per decision:** median 40 ms.

**The prediction** said partial improvement, fewer crashes in infeasible than `ss10_cal` without reaching those of `round8`, and that the duration of the low score would help little. It has held as far as can be checked: crashes in infeasible manoeuvres drop to less than half and stay somewhat above those of `round8`, without a significant difference.

## Conclusion

- **The world model knew it was going to crash; it was not being asked.** Without training anything, stopping when 2 of the 3 models imagine a crash lowers crashes in infeasible manoeuvres from 29.8 to 12.1 %, at the same price in completed manoeuvres.
- **`ss10_r` becomes the best configuration of the world model:** it replaces `cp10_v4a` (completes slightly more and crashes less) and closes the weak point of experiment 31 against it.
- **Against `round8`:** it completes more (8.4 points without noise, 2.4 with noise) and in infeasible manoeuvres it crashes slightly more without the difference being significant. `round8` remains the adopted model: all this is measured only in MuJoCo and with white noise.
- **What remains open:**
  - stopping mid-manoeuvre does not always avoid the impact (34 of 304 stopped crash while braking);
  - the rule abandons long manoeuvres that would have ended well;
  - the price is set by hand: the curve of step 2 is what must be taken to the supervisors to fix the safety criterion.
- **There are no further batches.** `eval_set_v11` is used; the next unused exam would be `eval_set_v12`.

## Status (9 Dec 2026): finished and confirmed on `eval_set_v11`

- Code, analysis, tasks and tests written. The 4 tests that do not need torch pass on the laptop (`tests/test_stop_rule.py`: the rule with the usual options does not change; persistence and imagined crash; the table-based count matches the exam rule; the choice respects the budget).
- **Functional test, `12459621`: it ran completely** (9 minutes).
  - The 6 new tests and the 14 of the latent model pass.
  - `ss10` with trace ends the same as the `ss10` of experiment 31 in the 600 episodes of `mj1`, and `ss10_cal` the same as its own: the new code changes nothing of what came before.
  - An arbitrary rule with all the pieces, actually driven, stops in the same episodes and at the same decision as the count on traces says (`check.py`: of 600, it does not set off in 12 and abandons in 18).
  - In the traces there are 1 359 imagined crashes in 30 682 decisions (each decision can add up to 3, one per model): the signal exists and does not fire all the time.
- **Step 1 done** (requested with "Yes, after the test"): `12459663_[0-6]`, from 10:33 to 10:57.
- **Step 2 done:** rule chosen with `choose.py`, in `runs/ensemble33/rule.json`.
- **Step 3 done:** `12460965_[0-1]`, `ss10_r` on the two development sets (`cluster/tasks/lat33_dev.txt`). It is a candidate.
- **Step 4 done:** `12461211` generates `eval_set_v11` (`lat33_v11.txt`) and, chained, `12461212_[0-5]` examines `ss10_r`, `ss10_cal`, `cp10_v4a` and `round8` (`lat33_conf.txt`). **`eval_set_v11` is now used.**
- The code is now in the main CESGA folder (synchronised on 9 Dec, with nothing running).

## Usage

```bash
# functional test (about 40 minutes: the latent-model tests take 22)
sbatch --job-name=lat33p --time=02:00:00 --export=ALL,TASKS=cluster/tasks/lat33_test.txt cluster/task_batch.sbatch
# 1. record the traces and the references on dev_edge_v1
sbatch --job-name=lat33t --array=0-6 --export=ALL,TASKS=cluster/tasks/lat33_traces.txt cluster/task_batch.sbatch
# 2. choose the rule (on the laptop, with the exams copied back)
uv run python experiments/33_latent_stop/choose.py --path runs/ensemble33/ss10t --out runs/ensemble33/rule.json
```

```bash
# 3. drive with the chosen rule in development
sbatch --job-name=lat33d --time=01:00:00 --array=0-1 --export=ALL,TASKS=cluster/tasks/lat33_dev.txt cluster/task_batch.sbatch
# 4. generate the new exam and confirm (once only)
J=$(sbatch --parsable --job-name=lat33v --export=ALL,TASKS=cluster/tasks/lat33_v11.txt cluster/task_batch.sbatch)
sbatch --dependency=afterok:$J --job-name=lat33c --array=0-5 --export=ALL,TASKS=cluster/tasks/lat33_conf.txt cluster/task_batch.sbatch
```

The exams of `ss10t` and `ss10_r` are stored in `runs/ensemble33/`; those of the references, in their usual folders (`runs/ensemble31/ss10_cal`, `runs/ensemble27/cp10_v4a`, `runs/physics20/round8`).
