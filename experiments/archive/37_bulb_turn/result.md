# Experiment 37 · Result

## walls6 (data/eval/dev_set_v2_walls6.json)

| System | Condition | Completes | Crashes | Crashes in infeasible | Bulb turns made | Time where it fits |
|---|---|---|---|---|---|---|
| `ss10_r` | mj1 | 88.1 % | 2.3 % | 20.0 % | 0 of 25 completed (25 where it fits) | 22.7 s |
| `bb10_r` | mj1 | 86.2 % | 3.5 % | 20.0 % | 0 of 24 completed (25 where it fits) | 21.7 s |
| `ss10_r` | base | 86.2 % | 2.0 % | 20.0 % | 0 of 23 completed (25 where it fits) | 23.7 s |
| `bb10_r` | base | 84.9 % | 2.7 % | 20.0 % | 0 of 24 completed (25 where it fits) | 23.6 s |

## walls2 (data/eval/dev_set_v2.json)

| System | Condition | Completes | Crashes | Crashes in infeasible | Bulb turns made | Time where it fits |
|---|---|---|---|---|---|---|
| `ss10_r` | mj1 | 93.3 % | 3.0 % | 9.5 % | – | – |
| `bb10_r` | mj1 | 77.1 % | 24.2 % | 61.9 % | – | – |
| `ss10_r` | base | 92.4 % | 2.7 % | 4.8 % | – | – |
| `bb10_r` | base | 73.7 % | 26.0 % | 58.7 % | – | – |

## Rules

- **P1, learns the bulb turn** (MuJoCo field): 0 % of the bulb-turn manoeuvres completed forwards only, where it fits (half is needed) → does not hold.
- **P2, not much slower** (those completed by both, 24): 21.7 s vs 21.8 s, -0.1 s (at most +5 s; p of being below +5 s = 1.76e-05) → holds.
- **P3, does not lose** (MuJoCo field and our own simulator): field: completes -1.8 points (p = 0.135), scenarios with a crash 13 more and 6 fewer (p = 0.167); in-house: completes -1.3 points (p = 0.341), scenarios with a crash 11 more and 7 fewer (p = 0.481) → holds.

**Candidate: no.** With the walls at 2 m (for information only): mj1: completes -16.2 points, scenarios with a crash 131 more and 4 fewer; base: completes -18.6 points, scenarios with a crash 144 more and 4 fewer.
