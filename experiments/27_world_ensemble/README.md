# Experiment 27 · Let the world model decide: three latent models choosing with their own imagination

**Question:** experiment 26 improved on round eight, but what imagined the manoeuvre was its hand-written simulator; of the world model only the policy was used. Can the same be achieved (more manoeuvres, fewer crashes, without depending on the repetition) if what imagines and chooses is the learned world model itself?

**Background.** Experiment 26 (not confirmed because of crashes) and the instruction of 3 December 2026: "we want it to be a world model".

## What is known before starting (development set, experiments 25 and 26)

- **There is room among the three models of experiment 25:** at least one of the three completes 95.3 % of the feasible manoeuvres (each one separately: 82.5 %, 86.4 % and 90.1 %); all three crash at once in only 3.8 % of the scenarios (at least one crashes in 24.3 %).
- **The latent model's crashes are mostly in the infeasible manoeuvres:** it attempts the manoeuvre and crashes in 32–60 % of them (round eight, in 6 %). In the feasible ones it crashes in 7–14 % (round eight, in 9 %).

## What is tested (fixed on 3 Dec 2026, before launching)

Nothing is trained. The three models of experiment 25 (`runs/latent25`) are used together (`latent.py`, several models separated by `+`):

- **At each decision (every 0.5 s), each model proposes its policy's command.** That makes 3 proposals.
- **Each model scores the 3 proposals by imagining in its own latent space:** it issues that command, continues with its policy for `im` decisions using its learned dynamics, reward and termination prediction, and closes with its learned value (`Agent.imagined_value`).
- **The proposal with the best score is issued.** The score combines those of the 3 models: the mean, or that of the most pessimistic (`pick=min`).
- **The hand-written simulator plays no part.** The only non-learned component is the particle filter that estimates the vehicle's 4 parameters, the same as in experiments 24–26.

| Name | Imagines | Combines the scores with |
|---|---|---|
| `cm0` / `cp0` | nothing: only the learned value | the mean / the most pessimistic |
| `cm3` / `cp3` | 3 decisions (1.5 s; the horizon it was trained with) | the mean / the most pessimistic |
| `cm10` / `cp10` | 10 decisions (5 s) | the mean / the most pessimistic |

- **Why it may work:** a model that is going to crash should give itself a worse score than one that is not, and it is enough for one of the three to know how to do the manoeuvre.
- **Why it may not work:** in experiments 21–25 imagining in the latent space never improved on the policy alone; switching model mid-manoeuvre may break it; and the models have not seen infeasible manoeuvres, so they may not recognise them.

## What it is compared against

`dev_set_v2`, `mj1` and `mj2` pooled, exact McNemar scenario by scenario. Usual criterion: **beats** if it completes at least 1.5 points more with p < 0.05 and does not crash in more scenarios with p < 0.05; **falls short** if it completes fewer with p < 0.05; **ties** otherwise.

- **Chosen variant:** the one with the fewest scenarios with a crash among those completing at least 86.4 % (what the median model alone achieves); if none reaches that, the one completing the most. The questions are answered with it.
- **Q1 · Does combining the models and choosing by imagining help?** Against `lat5f_pi` seed 1 (the median model: 86.4 %; 10.8 % crashes) and, as description, against the best seed (90.1 %; 10.0 %).
- **Q2 · Does imagining help, or is the learned value enough?** `cm3` against `cm0` and `cp3` against `cp0`; `cm10` and `cp10` as description.
- **Q3 · Is there a candidate for best model in this physics?** The same three conditions as experiment 26: it beats `round8` (81.2 %; 8.6 %) under the criterion; its crash percentage is not higher than that of `round8`, without a test; and it does not "fall short" against `oct_nocorr` (87.0 %; 7.9 %). If the chosen variant meets them, it is confirmed once on a new exam (`eval_set_v8`, seed 2035, 1 200 scenarios), with the rule of experiment 26.
- **Second batch, planned from now:** if the chosen variant does not meet the crash condition, a rule is added to not attempt, or to abandon, the manoeuvre based on what the world model itself predicts (its score and the disagreement among the three models, which are saved in this batch). The rule and its threshold will be fixed in this README before launching it.
- **Also given:** crashes separately in feasible and infeasible manoeuvres, how much each model drives, how often it switches, the time per decision and the breakdown by terrain and scenario type.

**Caveats written before seeing anything:**

- Six variants on the same set: the chosen one is favoured. That is why the new exam decides.
- In experiment 25 a 5-point advantage in development shrank to 1.6 on the exam; in 26, the crashes did not repeat.
- Everything is still measured only in MuJoCo.

## First batch: result (3 Dec 2026)

**In one line:** the ensemble of world models, choosing with its own imagination, completes 93.1 % of the feasible manoeuvres, more than anything before; it falls 0.3 points short of the crash condition (8.9 % against 8.6 %), because of the infeasible manoeuvres.

All six exams finished correctly. `dev_set_v2`, `mj1` and `mj2` pooled:

| Model | Completes | Crashes | Crashes in feasible | Crashes in infeasible | Time per decision |
|---|---|---|---|---|---|
| `round8` | 81.2 % | 8.6 % | 8.8 % | 6.3 % | 210 ms |
| `oct_nocorr` | 87.0 % | 7.9 % | 7.4 % | 12.7 % | 139 ms |
| `oct0_lat` (experiment 26) | 91.3 % | 8.3 % | 6.2 % | 26.2 % | 153 ms |
| `lat5f_pi`, seed 1 / seed 2 | 86.4 / 90.1 % | 10.8 / 10.0 % | 8.3 / 7.4 % | 32.5 / 32.5 % | |
| `cm0` / `cp0` (no imagining) | 89.3 / 90.0 % | 12.8 / 10.9 % | 8.7 / 7.4 % | 47.6 / 41.3 % | 39 ms |
| `cm3` / `cp3` (1.5 s) | 92.5 / 92.3 % | 9.0 / 9.4 % | 6.4 / 6.2 % | 31.0 / 36.5 % | 47 ms |
| `cm10` / **`cp10`** (5 s) | 92.6 / **93.1 %** | 9.2 / **8.9 %** | 5.6 / **5.4 %** | 39.7 / 38.9 % | 57 ms |

- **Chosen variant: `cp10`** (the one with the fewest scenarios with a crash among those above 86.4 %: 107).
- **Q1 · Does combining the models and choosing by imagining help? Yes: beats.** Against the median model alone, +6.7 points (95 scenarios for, 23 against, p < 0.0001) and fewer crashes (8.9 % against 10.8 %, p = 0.04). It also beats the best seed alone (90.1 %).
- **Q2 · Does imagining help? Yes, for the first time in this line of work.** `cm3` against `cm0`: +3.2 points (p = 0.0001) and fewer crashes (9.0 % against 12.8 %, p < 0.0001). `cp3` against `cp0`: +2.2 points (p = 0.009). Imagining 5 s instead of 1.5 s adds little (less than a point).
- **Q3 · Candidate? No, by 0.3 points of crashes.** `cp10` beats `round8` (+11.9 points; 141 / 13, p < 0.0001) and `oct_nocorr` (+6.1; p < 0.0001), but it crashes in 8.9 % of the scenarios and `round8` in 8.6 %.
- **Where the crashes are:** in the feasible manoeuvres `cp10` crashes less than anyone (5.4 %; `round8` 8.8 %). In the infeasible ones it attempts them and crashes in 38.9 % (`round8` 6.3 %).
- **The three models drive in equal shares** (a third of the decisions each) and the chosen one switches in half of the decisions, without that breaking the manoeuvre.
- **By terrain** (`cp10`, with crashes in brackets): `mj0` 94.6 (5.2) %; `mj1` 95.9 (5.8) %; `mj2` 90.3 (12.0) %; `mj1s` 95.2 (5.5) %.

## Second batch (fixed on 3 Dec 2026, before launching it)

As planned, a rule is added to `cp10` to not attempt, or to abandon, the manoeuvre using what the world model itself predicts.

**What was looked at in the first batch to fix it** (`cp10`, same episodes):

- **The score the models give to the chosen command at the first decision separates the infeasible manoeuvres** (area under the curve 0.90) and the episodes ending in a crash (0.82). The disagreement among the three models separates nothing (0.37–0.47) and is not used.
- **The minimum score along the episode** does too (0.84 for crashes): below −10 lie 37 % of the episodes with a crash and 1.4 % of those that end well; below −5, 45 % and 2.8 %.
- **Calculation done on those episodes** (do not attempt if the first score falls below the threshold): with 4, 92.6 % completed and 7.4 % crashes; with 6, 91.7 % and 6.5 %; with 9, 90.5 % and 5.5 %. These are calculations on the same data the thresholds are chosen with: optimistic.

**Rules** (`latent.py`, options `veto` and `abort`; the score is the mean of the three models for the chosen command):

- **Do not attempt (`veto=u`):** if at the first decision the score falls below u, the vehicle does not set off.
- **Abandon (`abort=u`):** if later it drops below u, it brakes and stays stopped.

| Name | Rule |
|---|---|
| `cp10_v4` / `cp10_v6` / `cp10_v9` | do not attempt below 4 / 6 / 9 |
| `cp10_v4a` | do not attempt below 4 and abandon below −10 |
| `cp10_v6a` | do not attempt below 6 and abandon below −5 |

- **Candidate:** among the variants meeting the three conditions of Q3 **and also crashing in at most 6.6 %** of the scenarios (2 points fewer than `round8`: in experiment 26 the crashes rose 1.5 points from the development set to the exam), the one completing the most manoeuvres. If none drops below 6.6 %, the one crashing least among those meeting the three conditions.
- **Confirmation, once only:** `eval_set_v8` (seed 2035, 1 200 scenarios), `mj1` and `mj2`. It is confirmed if it completes at least 1.5 points more than `round8` with p < 0.05 and its crash percentage is not higher than that of `round8`, without a test. Against `oct_nocorr` it is reported.
- **There is no third batch.**

## Second batch: result (3 Dec 2026)

**In one line:** the rule does what was expected; the candidate is `cp10_v4a`, with 91.8 % of manoeuvres and 6.1 % crashes.

All five exams finished correctly. `dev_set_v2`, `mj1` and `mj2` pooled:

| Variant | Completes | Crashes | Crashes in feasible | Crashes in infeasible | Does not set off (feasible / infeasible) | Abandons (feasible / infeasible) |
|---|---|---|---|---|---|---|
| `round8` | 81.2 % | 8.6 % | 8.8 % | 6.3 % | | |
| `cp10` | 93.1 % | 8.9 % | 5.4 % | 38.9 % | | |
| `cp10_v4` | 92.6 % | 7.7 % | 5.2 % | 28.6 % | 0.7 / 22.2 % | |
| `cp10_v6` | 91.7 % | 6.8 % | 4.8 % | 23.0 % | 2.0 / 30.2 % | |
| `cp10_v9` | 90.3 % | 5.9 % | 4.5 % | 18.3 % | 4.1 / 42.9 % | |
| **`cp10_v4a`** | **91.8 %** | **6.1 %** | 4.2 % | 22.2 % | 0.7 / 22.2 % | 2.7 / 13.5 % |
| `cp10_v6a` | 89.9 % | 5.4 % | 4.1 % | 16.7 % | 2.0 / 30.2 % | 3.4 / 14.3 % |

- **The prior calculations held:** for not attempting with 4, 6 and 9, 92.6 / 91.7 / 90.5 % and 7.4 / 6.5 / 5.5 % crashes were expected.
- **All five variants meet the three conditions of Q3.** Those crashing in at most 6.6 %: `cp10_v9`, `cp10_v4a` and `cp10_v6a`. Of these, the one completing the most is **`cp10_v4a`**: candidate.
- **`cp10_v4a` against `round8`:** +10.6 points (136 scenarios for, 22 against, p < 0.0001) and fewer crashes (6.1 % against 8.6 %; 53 / 83, p = 0.013). Against `oct_nocorr`: +4.8 points (p < 0.0001), crashes 6.1 % against 7.9 % (p = 0.07).
- **What the rule costs:** 1.3 points of manoeuvres against `cp10` (14 scenarios).
- **By terrain** (`cp10_v4a`, crashes in brackets): `mj0` 93.5 (3.7) %; `mj1` 94.2 (3.2) %; `mj2` 89.4 (9.0) %; `mj1s` 93.3 (3.0) %.

## Confirmation on `eval_set_v8` (3 Dec 2026)

**In one line: confirmed.** On a new exam, `cp10_v4a` completes 89.3 % of the feasible manoeuvres against 82.1 % for `round8`, and crashes in fewer scenarios (6.8 % against 8.9 %).

The exam and the five jobs finished correctly. `eval_set_v8` (seed 2035; 1 087 feasible scenarios out of 1 200), `mj1` and `mj2` pooled:

| Model | Completes | Crashes | Crashes in feasible | Crashes in infeasible | Time per decision (median) |
|---|---|---|---|---|---|
| `round8` | 82.1 % | 8.9 % | 8.6 % | 11.5 % | 206 ms |
| `oct_nocorr` | 85.7 % | 9.0 % | 8.4 % | 14.6 % | 143 ms |
| **`cp10_v4a`** | **89.3 %** | **6.8 %** | 5.4 % | 20.8 % | 54 ms |

- **Against `round8` (deciding): confirmed.** +7.3 points (219 / 61, p < 0.0001) and a lower crash percentage: 6.8 % against 8.9 % (110 / 159, p = 0.003).
- **Against `oct_nocorr` (reported): beats.** +3.6 points (161 / 82, p < 0.0001) and fewer crashes (6.8 % against 9.0 %, p = 0.001).
- **What drops relative to development:** from 91.8 % to 89.3 % in manoeuvres and from 6.1 % to 6.8 % in crashes. The advantage over `round8` goes from 10.6 to 7.3 points.
- **By terrain:** almost all the advantage is on the difficult terrain. `mj2`: 86.1 % against 73.3 % (+12.8; crashes 9.7 % against 13.4 %). `mj1`: 92.5 % against 90.8 % (+1.7, p = 0.056; crashes 4.0 % against 4.3 %).
- **By scenario type** (`round8` / `oct_nocorr` / `cp10_v4a`, crashes in brackets): `id` 81.4 (7.5) / 85.2 (7.9) / 90.5 (3.5) %; `ood_geometry` 91.4 (3.8) / 95.0 (2.7) / 96.0 (1.5) %; `ood_dynamics` 77.7 (10.4) / 84.5 (7.5) / 84.9 (11.2) %; `ood_joint` 87.0 (4.6) / 89.9 (4.4) / 86.8 (6.7) %; `feasibility_edge` 62.1 (19.0) / 62.5 (23.8) / 86.2 (12.2) %.
- **Where it does not win:** with unseen vineyard and vehicle at once (`ood_joint`) it ties in manoeuvres and crashes slightly more, and with unseen vehicles it crashes like `round8` or slightly more. In the infeasible manoeuvres it still crashes more (20.8 % against 11.5 %).
- **The rule on the exam:** it does not set off in 1.5 % of the feasible and 21.2 % of the infeasible ones; it abandons in 1.7 % and 18.6 %.

## Conclusion

- **It is the first end-to-end learned model that beats round eight on a new exam, in manoeuvres and in crashes at once,** and it decides in a quarter of the time. What imagines and chooses is the world model; it uses nothing from the hand-written simulator.
- **What made it possible:** combining three models (+3 to +7 points over a single one), choosing by imagining in the latent space (+2 to +3 over the learned value) and letting the model's own score decide when not to attempt the manoeuvre (−2.8 points of crashes for −1.3 of manoeuvres).
- **What it is not:**
  - It is not yet the project's best model. It is trained and measured only in MuJoCo; round eight was adopted with a safety criterion in our own simulator, where this model has not been measured.
  - It is not a comparison between equals: the latent model was trained in MuJoCo and round eight has not seen it.
  - The filter estimating the vehicle's 4 parameters is still round eight's, with its hand-written vehicle model.
  - The rule's thresholds come from `dev_set_v2`; in another physics or with another reward they would have to be fixed again.
- **What this result would call for next:** training the models while seeing infeasible manoeuvres (they have not seen them so far, which is why they crash in one of every five), and measuring it in our own simulator.
- **`eval_set_v8` is now used.** Nothing has been touched after seeing it.

## Usage

```bash
sbatch --job-name=ens27 --array=0-5 --export=ALL,TASKS=cluster/tasks/ens27_dev.txt cluster/task_batch.sbatch
sbatch --job-name=ens27b --array=0-4 --export=ALL,TASKS=cluster/tasks/ens27_t2.txt cluster/task_batch.sbatch
# confirmation: new exam and exams
sbatch --job-name=gen8 --array=0 --export=ALL,TASKS=cluster/tasks/ens27_v8_gen.txt cluster/task_batch.sbatch
sbatch --job-name=ens27c --array=0-4 --export=ALL,TASKS=cluster/tasks/ens27_conf.txt cluster/task_batch.sbatch
```

The exams are stored in `runs/ensemble27/`.
