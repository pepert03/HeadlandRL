# Experiment 37 · Result

## walls6 (data/eval/dev_set_v2_walls6.json)

| System | Condition | Completes | Crashes | Crashes in infeasible | Bulb turns made | Time where it fits |
|---|---|---|---|---|---|---|
| `ss10_r` | mj1 | 88.1 % | 2.3 % | 20.0 % | 0 of 25 completed (25 where it fits) | 22.7 s |
| `bc10_r` | mj1 | 86.2 % | 2.7 % | 20.0 % | 18 of 23 completed (25 where it fits) | 26.8 s |
| `ss10_r` | base | 86.2 % | 2.0 % | 20.0 % | 0 of 23 completed (25 where it fits) | 23.7 s |
| `bc10_r` | base | 83.7 % | 2.0 % | 0.0 % | 16 of 23 completed (25 where it fits) | 29.5 s |

## walls2 (data/eval/dev_set_v2.json)

| System | Condition | Completes | Crashes | Crashes in infeasible | Bulb turns made | Time where it fits |
|---|---|---|---|---|---|---|
| `ss10_r` | mj1 | 93.3 % | 3.0 % | 9.5 % | – | – |
| `bc10_r` | mj1 | 67.6 % | 32.5 % | 69.8 % | – | – |
| `ss10_r` | base | 92.4 % | 2.7 % | 4.8 % | – | – |
| `bc10_r` | base | 68.3 % | 31.2 % | 73.0 % | – | – |

## Rules

- **P1, learns the bulb turn** (MuJoCo field): 78 % of the bulb-turn manoeuvres completed forwards only, where it fits (half is needed) → holds.
- **P2, not much slower** (those completed by both, 23): 26.8 s vs 21.9 s, +5.0 s (at most +5 s; p of being below +5 s = 0.277) → holds.
- **P3, does not lose** (MuJoCo field and our own simulator): field: completes -1.8 points (p = 0.152), scenarios with a crash 11 more and 9 fewer (p = 0.824); in-house: completes -2.5 points (p = 0.0627), scenarios with a crash 9 more and 9 fewer (p = 1) → does not hold.

**Candidate: no.** With the walls at 2 m (for information only): mj1: completes -25.7 points, scenarios with a crash 183 more and 6 fewer; base: completes -24.0 points, scenarios with a crash 175 more and 4 fewer.
