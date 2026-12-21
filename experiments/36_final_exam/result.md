# Final exam: eval_set_v12 (1200 scenarios, 1070 feasible)

## Feasible manoeuvres completed (%; in brackets, % of scenarios with a crash · % of infeasible ones with a crash)

| Condition | `classical` | `fpert` | `round8` | `cp10_v4a` | `ss10_r` | `nostop_ss10` |
|---|---|---|---|---|---|---|
| in-house (`base`) | 45.3 (47.5 · 86.2) | 64.6 (37.5 · 100.0) | 92.5 (0.3 · 0.0) | 91.2 (3.0 · 6.9) | 93.2 (1.5 · 4.6) | 94.8 (4.2 · 24.6) |
| in-house + noise (`sensors`) | 45.8 (46.4 · 80.8) | 65.6 (37.2 · 100.0) | 92.2 (1.0 · 1.5) | 92.0 (3.8 · 10.0) | 92.6 (2.0 · 7.7) | 94.6 (4.8 · 28.5) |
| in-house + actuators (`held_out`) | 41.9 (48.7 · 83.8) | 60.5 (41.0 · 100.0) | 90.5 (2.1 · 4.6) | 88.7 (5.1 · 10.8) | 89.0 (2.8 · 9.2) | 91.3 (5.2 · 26.9) |
| in-house + noise + actuators (`both`) | 40.3 (49.9 · 80.0) | 60.8 (40.4 · 100.0) | 90.8 (2.2 · 6.2) | 89.0 (5.4 · 12.3) | 89.7 (3.7 · 10.0) | 91.8 (6.4 · 30.8) |
| MuJoCo field (`mj1`) | 47.8 (45.8 · 84.6) | 61.6 (39.8 · 100.0) | 89.6 (4.5 · 6.9) | 93.3 (3.8 · 12.3) | 94.2 (1.5 · 6.2) | 96.4 (4.1 · 28.5) |
| MuJoCo hard field (`mj2`) | 45.3 (45.8 · 83.8) | 56.5 (43.5 · 98.5) | 72.8 (14.2 · 9.2) | 86.7 (10.0 · 25.4) | 86.0 (6.6 · 15.4) | 89.1 (10.0 · 43.1) |
| MuJoCo field + noise (`mj1s`) | 45.6 (46.7 · 81.5) | 63.8 (38.2 · 100.0) | 92.4 (2.2 · 3.8) | 93.0 (4.0 · 10.0) | 94.4 (2.1 · 10.8) | 96.2 (5.0 · 34.6) |
| MuJoCo actuators (new) (`mjr`) | 46.4 (47.7 · 83.1) | 57.0 (43.2 · 99.2) | 86.9 (7.7 · 10.8) | 90.6 (6.4 · 16.2) | 92.9 (1.8 · 6.9) | 95.1 (4.6 · 30.8) |
| MuJoCo mud (new) (`mjb`) | 49.1 (45.2 · 85.4) | 62.2 (39.2 · 100.0) | 79.9 (9.6 · 13.8) | 92.1 (6.2 · 26.2) | 93.4 (2.2 · 8.5) | 95.9 (5.3 · 35.4) |
| MuJoCo slope (new) (`mjl`) | 43.6 (49.5 · 85.4) | 54.3 (46.3 · 100.0) | 69.1 (18.5 · 17.7) | 85.0 (13.0 · 32.3) | 82.6 (6.7 · 15.4) | 90.5 (10.6 · 43.1) |
| MuJoCo slope + actuators (new) (`mjlr`) | 42.7 (50.0 · 85.4) | 51.6 (47.8 · 99.2) | 67.1 (20.2 · 17.7) | 82.2 (15.3 · 36.2) | 78.7 (7.7 · 19.2) | 88.5 (11.5 · 46.9) |

## Claims fixed before launching

- **A1: `ss10_r` vs `round8` → the prediction holds in 2 of 2 blocks**
  - field (predicted "beats"): **beats** — 90.1 vs 81.2 (+8.9; 237/47, p = 1.1e-31); crashes 4.0 vs 9.3 (52/179, p = 1.6e-17)
  - field (predicted "replaces"): **beats** — 94.4 vs 92.4 (+2.0; 45/24, p = 0.015); crashes 2.1 vs 2.2 (21/22, p = 1)
- **A2: `ss10_r` vs `round8` → the prediction holds in 4 of 4 blocks**
  - actuators (predicted "beats"): **beats** — 92.9 vs 86.9 (+6.0; 88/24, p = 9e-10); crashes 1.8 vs 7.7 (16/87, p = 5.4e-13)
  - mud (predicted "beats"): **beats** — 93.4 vs 79.9 (+13.5; 164/20, p = 2.6e-29); crashes 2.2 vs 9.6 (21/109, p = 1.6e-15)
  - hillside (predicted "beats"): **beats** — 82.6 vs 69.1 (+13.6; 198/53, p = 7.2e-21); crashes 6.7 vs 18.5 (41/183, p = 1.3e-22)
  - hillside + actuators (predicted "beats"): **beats** — 78.7 vs 67.1 (+11.6; 201/77, p = 6.2e-14); crashes 7.7 vs 20.2 (50/200, p = 2e-22)
- **A3: `ss10_r` vs `round8` → the prediction holds in 2 of 2 blocks**
  - own no noise (predicted "replaces"): **replaces** — 91.1 vs 91.5 (-0.4; 78/87, p = 0.53); crashes 2.1 vs 1.2 (49/27, p = 0.015)
  - own noise (predicted "replaces"): **replaces** — 91.2 vs 91.5 (-0.4; 71/79, p = 0.57); crashes 2.8 vs 1.6 (57/27, p = 0.0014)
- **A4: `ss10_r` vs `cp10_v4a` → the prediction holds in 2 of 2 blocks**
  - field (predicted "replaces"): **replaces** — 90.1 vs 90.0 (+0.1; 89/87, p = 0.94); crashes 4.0 vs 6.9 (39/108, p = 1.1e-08)
  - field (predicted "replaces"): **replaces** — 94.4 vs 93.0 (+1.4; 38/23, p = 0.072); crashes 2.1 vs 4.0 (16/39, p = 0.0027)
- **A5: `round8` vs `classical` → the prediction holds in 8 of 8 blocks**
  - own no noise (predicted "beats"): **beats** — 91.5 vs 43.6 (+47.9; 1034/9, p = 8.3e-293); crashes 1.2 vs 48.1 (1/1126, p = 0)
  - own noise (predicted "beats"): **beats** — 91.5 vs 43.0 (+48.5; 1047/9, p = 1.1e-296); crashes 1.6 vs 48.2 (8/1126, p = 0)
  - field (predicted "beats"): **beats** — 81.2 vs 46.5 (+34.7; 814/72, p = 5.9e-160); crashes 9.3 vs 45.8 (58/933, p = 4.7e-204)
  - field (predicted "beats"): **beats** — 92.4 vs 45.6 (+46.8; 506/5, p = 8.6e-143); crashes 2.2 vs 46.7 (6/540, p = 3.1e-151)
  - actuators (predicted "beats"): **beats** — 86.9 vs 46.4 (+40.6; 449/15, p = 2.6e-112); crashes 7.7 vs 47.7 (12/492, p = 1.9e-128)
  - mud (predicted "beats"): **beats** — 79.9 vs 49.1 (+30.8; 365/35, p = 2.1e-70); crashes 9.6 vs 45.2 (21/448, p = 2.1e-105)
  - hillside (predicted "beats"): **beats** — 69.1 vs 43.6 (+25.4; 361/89, p = 6.7e-40); crashes 18.5 vs 49.5 (66/438, p = 2.2e-68)
  - hillside + actuators (predicted "beats"): **beats** — 67.1 vs 42.7 (+24.4; 350/89, p = 1.2e-37); crashes 20.2 vs 50.0 (73/431, p = 8.1e-63)
- **A6: `ss10_r` vs `classical` → the prediction holds in 8 of 8 blocks**
  - own no noise (predicted "beats"): **beats** — 91.1 vs 43.6 (+47.5; 1034/18, p = 1.4e-278); crashes 2.1 vs 48.1 (10/1113, p = 0)
  - own noise (predicted "beats"): **beats** — 91.2 vs 43.0 (+48.1; 1050/20, p = 2.1e-280); crashes 2.8 vs 48.2 (16/1104, p = 0)
  - field (predicted "beats"): **beats** — 90.1 vs 46.5 (+43.6; 966/34, p = 3.7e-238); crashes 4.0 vs 45.8 (25/1027, p = 7.3e-267)
  - field (predicted "beats"): **beats** — 94.4 vs 45.6 (+48.8; 532/10, p = 7.9e-143); crashes 2.1 vs 46.7 (6/541, p = 1.6e-151)
  - actuators (predicted "beats"): **beats** — 92.9 vs 46.4 (+46.5; 513/15, p = 1e-130); crashes 1.8 vs 47.7 (4/555, p = 4.3e-159)
  - mud (predicted "beats"): **beats** — 93.4 vs 49.1 (+44.3; 486/12, p = 1.1e-126); crashes 2.2 vs 45.2 (5/520, p = 6e-147)
  - hillside (predicted "beats"): **beats** — 82.6 vs 43.6 (+39.0; 460/43, p = 3.2e-89); crashes 6.7 vs 49.5 (26/540, p = 4.5e-126)
  - hillside + actuators (predicted "beats"): **beats** — 78.7 vs 42.7 (+36.0; 454/69, p = 1.7e-70); crashes 7.7 vs 50.0 (34/542, p = 7.7e-119)

## The stopping rule: `ss10_r` vs `nostop_ss10` (descriptive)

- own no noise: completes 91.1 vs 93.0 (0/42, p = 4.5e-13); crashes in infeasible 6.9 vs 25.8 (0/49, p = 3.6e-15)
- own noise: completes 91.2 vs 93.2 (0/43, p = 2.3e-13); crashes in infeasible 8.8 vs 29.6 (0/54, p = 1.1e-16)
- field: completes 90.1 vs 92.7 (0/56, p = 2.8e-17); crashes in infeasible 10.8 vs 35.8 (0/65, p = 5.4e-20)
- field: completes 94.4 vs 96.2 (0/19, p = 3.8e-06); crashes in infeasible 10.8 vs 34.6 (0/31, p = 9.3e-10)
- actuators: completes 92.9 vs 95.1 (0/24, p = 1.2e-07); crashes in infeasible 6.9 vs 30.8 (0/31, p = 9.3e-10)
- mud: completes 93.4 vs 95.9 (0/27, p = 1.5e-08); crashes in infeasible 8.5 vs 35.4 (0/35, p = 5.8e-11)
- hillside: completes 82.6 vs 90.5 (0/84, p = 1e-25); crashes in infeasible 15.4 vs 43.1 (2/38, p = 1.5e-09)
- hillside + actuators: completes 78.7 vs 88.5 (0/105, p = 4.9e-32); crashes in infeasible 19.2 vs 46.9 (3/39, p = 5.6e-09)
