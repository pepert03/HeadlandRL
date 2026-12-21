# Final exam: eval_set_v12 (1200 scenarios, 1070 feasible)

## Feasible manoeuvres completed (%; in brackets, % of scenarios with a crash · % of infeasible ones with a crash)

| Condition | `classical` | `mppi` | `round8` | `round8_nocorr` | `ss10_r` |
|---|---|---|---|---|---|
| in-house (`base`) | 45.3 (47.5 · 86.2) | 77.5 (0.1 · 0.0) | 92.5 (0.3 · 0.0) | 92.3 (0.4 · 0.0) | 93.2 (1.5 · 4.6) |
| in-house + noise (`sensors`) | 45.8 (46.4 · 80.8) | 68.2 (0.8 · 2.3) | 92.2 (1.0 · 1.5) | 92.3 (0.9 · 1.5) | 92.6 (2.0 · 7.7) |
| in-house + actuators (`held_out`) | 41.9 (48.7 · 83.8) | 72.7 (3.4 · 3.1) | 90.5 (2.1 · 4.6) | 88.4 (3.6 · 6.2) | 89.0 (2.8 · 9.2) |
| in-house + noise + actuators (`both`) | 40.3 (49.9 · 80.0) | 65.3 (4.1 · 6.2) | 90.8 (2.2 · 6.2) | 89.7 (3.1 · 4.6) | 89.7 (3.7 · 10.0) |
| MuJoCo field (`mj1`) | 47.8 (45.8 · 84.6) | 79.0 (1.6 · 3.1) | 89.6 (4.5 · 6.9) | 91.5 (4.2 · 7.7) | 94.2 (1.5 · 6.2) |
| MuJoCo hard field (`mj2`) | 45.3 (45.8 · 83.8) | 70.6 (11.2 · 21.5) | 72.8 (14.2 · 9.2) | 80.7 (13.2 · 20.8) | 86.0 (6.6 · 15.4) |
| MuJoCo field + noise (`mj1s`) | 45.6 (46.7 · 81.5) | 71.9 (2.2 · 11.5) | 92.4 (2.2 · 3.8) | 92.0 (2.9 · 6.2) | 94.4 (2.1 · 10.8) |
| MuJoCo actuators (new) (`mjr`) | 46.4 (47.7 · 83.1) | 75.6 (8.2 · 10.8) | 86.9 (7.7 · 10.8) | 86.7 (8.9 · 17.7) | 92.9 (1.8 · 6.9) |
| MuJoCo mud (new) (`mjb`) | 49.1 (45.2 · 85.4) | 77.9 (4.5 · 13.8) | 79.9 (9.6 · 13.8) | 81.8 (11.2 · 20.0) | 93.4 (2.2 · 8.5) |
| MuJoCo slope (new) (`mjl`) | 43.6 (49.5 · 85.4) | 69.8 (15.2 · 22.3) | 69.1 (18.5 · 17.7) | 79.0 (15.8 · 16.2) | 82.6 (6.7 · 15.4) |
| MuJoCo slope + actuators (new) (`mjlr`) | 42.7 (50.0 · 85.4) | 67.4 (17.6 · 24.6) | 67.1 (20.2 · 17.7) | 76.3 (18.0 · 18.5) | 78.7 (7.7 · 19.2) |

## Claims fixed before launching

- **B1: `ss10_r` vs `mppi` → the prediction holds in 8 of 8 blocks**
  - own no noise (predicted "beats"): **beats** — 91.1 vs 75.1 (+16.0; 388/46, p = 1.7e-68); crashes 2.1 vs 1.8 (49/40, p = 0.4)
  - own noise (predicted "beats"): **beats** — 91.2 vs 66.8 (+24.4; 554/32, p = 5e-124); crashes 2.8 vs 2.5 (58/49, p = 0.44)
  - field (predicted "beats"): **beats** — 90.1 vs 74.8 (+15.3; 387/59, p = 3.4e-60); crashes 4.0 vs 6.4 (61/118, p = 2.5e-05)
  - field (predicted "beats"): **beats** — 94.4 vs 71.9 (+22.5; 248/7, p = 4.5e-64); crashes 2.1 vs 2.2 (23/24, p = 1)
  - actuators (predicted "beats"): **beats** — 92.9 vs 75.6 (+17.3; 209/24, p = 5.1e-38); crashes 1.8 vs 8.2 (16/94, p = 1.3e-14)
  - mud (predicted "beats"): **beats** — 93.4 vs 77.9 (+15.4; 185/20, p = 1.2e-34); crashes 2.2 vs 4.5 (20/47, p = 0.0013)
  - hillside (predicted "beats"): **beats** — 82.6 vs 69.8 (+12.8; 194/57, p = 1.2e-18); crashes 6.7 vs 15.2 (54/156, p = 1.1e-12)
  - hillside + actuators (predicted "beats"): **beats** — 78.7 vs 67.4 (+11.3; 201/80, p = 3.5e-13); crashes 7.7 vs 17.6 (61/180, p = 8.2e-15)
- **B2: `round8` vs `mppi` → the prediction holds in 2 of 2 blocks**
  - own no noise (predicted "beats"): **beats** — 91.5 vs 75.1 (+16.4; 370/19, p = 1.4e-85); crashes 1.2 vs 1.8 (19/32, p = 0.092)
  - own noise (predicted "beats"): **beats** — 91.5 vs 66.8 (+24.8; 543/13, p = 5.9e-142); crashes 1.6 vs 2.5 (29/50, p = 0.024)
- **B3: `ss10_r` vs `round8_nocorr` → the prediction holds in 1 of 1 blocks**
  - field (predicted "beats"): **beats** — 90.1 vs 86.1 (+4.0; 152/67, p = 9.1e-09); crashes 4.0 vs 8.7 (51/163, p = 7.6e-15)
- **B4: `ss10_r` vs `round8_nocorr` → the prediction holds in 3 of 4 blocks**
  - actuators (predicted "beats"): **beats** — 92.9 vs 86.7 (+6.2; 92/26, p = 7.7e-10); crashes 1.8 vs 8.9 (18/104, p = 6.8e-16)
  - mud (predicted "beats"): **beats** — 93.4 vs 81.8 (+11.6; 146/22, p = 1.2e-23); crashes 2.2 vs 11.2 (18/125, p = 6.7e-21)
  - hillside (predicted "beats"): **beats** — 82.6 vs 79.0 (+3.6; 119/80, p = 0.0069); crashes 6.7 vs 15.8 (50/159, p = 2e-14)
  - hillside + actuators (predicted "beats"): **replaces** (does NOT hold) — 78.7 vs 76.3 (+2.4; 119/93, p = 0.086); crashes 7.7 vs 18.0 (57/181, p = 3.2e-16)

## The stopping rule: `ss10_r` vs `nostop_ss10` (descriptive)

- own no noise: completes 91.1 vs 93.0 (0/42, p = 4.5e-13); crashes in infeasible 6.9 vs 25.8 (0/49, p = 3.6e-15)
- own noise: completes 91.2 vs 93.2 (0/43, p = 2.3e-13); crashes in infeasible 8.8 vs 29.6 (0/54, p = 1.1e-16)
- field: completes 90.1 vs 92.7 (0/56, p = 2.8e-17); crashes in infeasible 10.8 vs 35.8 (0/65, p = 5.4e-20)
- field: completes 94.4 vs 96.2 (0/19, p = 3.8e-06); crashes in infeasible 10.8 vs 34.6 (0/31, p = 9.3e-10)
- actuators: completes 92.9 vs 95.1 (0/24, p = 1.2e-07); crashes in infeasible 6.9 vs 30.8 (0/31, p = 9.3e-10)
- mud: completes 93.4 vs 95.9 (0/27, p = 1.5e-08); crashes in infeasible 8.5 vs 35.4 (0/35, p = 5.8e-11)
- hillside: completes 82.6 vs 90.5 (0/84, p = 1e-25); crashes in infeasible 15.4 vs 43.1 (2/38, p = 1.5e-09)
- hillside + actuators: completes 78.7 vs 88.5 (0/105, p = 4.9e-32); crashes in infeasible 19.2 vs 46.9 (3/39, p = 5.6e-09)
