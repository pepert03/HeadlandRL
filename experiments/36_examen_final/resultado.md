# Examen final: eval_set_v12 (1200 escenarios, 1070 posibles)

## Maniobras posibles completadas (%; entre paréntesis, % de escenarios con choque · % de imposibles con choque)

| Condición | `clasico` | `fpert` | `octava` | `cp10_v4a` | `ss10_r` | `sr_ss10` |
|---|---|---|---|---|---|---|
| propio (`base`) | 45.3 (47.5 · 86.2) | 64.6 (37.5 · 100.0) | 92.5 (0.3 · 0.0) | 91.2 (3.0 · 6.9) | 93.2 (1.5 · 4.6) | 94.8 (4.2 · 24.6) |
| propio + ruido (`sensores`) | 45.8 (46.4 · 80.8) | 65.6 (37.2 · 100.0) | 92.2 (1.0 · 1.5) | 92.0 (3.8 · 10.0) | 92.6 (2.0 · 7.7) | 94.6 (4.8 · 28.5) |
| propio + actuadores (`reservada`) | 41.9 (48.7 · 83.8) | 60.5 (41.0 · 100.0) | 90.5 (2.1 · 4.6) | 88.7 (5.1 · 10.8) | 89.0 (2.8 · 9.2) | 91.3 (5.2 · 26.9) |
| propio + ruido + actuadores (`ambas`) | 40.3 (49.9 · 80.0) | 60.8 (40.4 · 100.0) | 90.8 (2.2 · 6.2) | 89.0 (5.4 · 12.3) | 89.7 (3.7 · 10.0) | 91.8 (6.4 · 30.8) |
| MuJoCo campo (`mj1`) | 47.8 (45.8 · 84.6) | 61.6 (39.8 · 100.0) | 89.6 (4.5 · 6.9) | 93.3 (3.8 · 12.3) | 94.2 (1.5 · 6.2) | 96.4 (4.1 · 28.5) |
| MuJoCo campo difícil (`mj2`) | 45.3 (45.8 · 83.8) | 56.5 (43.5 · 98.5) | 72.8 (14.2 · 9.2) | 86.7 (10.0 · 25.4) | 86.0 (6.6 · 15.4) | 89.1 (10.0 · 43.1) |
| MuJoCo campo + ruido (`mj1s`) | 45.6 (46.7 · 81.5) | 63.8 (38.2 · 100.0) | 92.4 (2.2 · 3.8) | 93.0 (4.0 · 10.0) | 94.4 (2.1 · 10.8) | 96.2 (5.0 · 34.6) |
| MuJoCo actuadores (nueva) (`mjr`) | 46.4 (47.7 · 83.1) | 57.0 (43.2 · 99.2) | 86.9 (7.7 · 10.8) | 90.6 (6.4 · 16.2) | 92.9 (1.8 · 6.9) | 95.1 (4.6 · 30.8) |
| MuJoCo barro (nueva) (`mjb`) | 49.1 (45.2 · 85.4) | 62.2 (39.2 · 100.0) | 79.9 (9.6 · 13.8) | 92.1 (6.2 · 26.2) | 93.4 (2.2 · 8.5) | 95.9 (5.3 · 35.4) |
| MuJoCo ladera (nueva) (`mjl`) | 43.6 (49.5 · 85.4) | 54.3 (46.3 · 100.0) | 69.1 (18.5 · 17.7) | 85.0 (13.0 · 32.3) | 82.6 (6.7 · 15.4) | 90.5 (10.6 · 43.1) |
| MuJoCo ladera + actuadores (nueva) (`mjlr`) | 42.7 (50.0 · 85.4) | 51.6 (47.8 · 99.2) | 67.1 (20.2 · 17.7) | 82.2 (15.3 · 36.2) | 78.7 (7.7 · 19.2) | 88.5 (11.5 · 46.9) |

## Afirmaciones fijadas antes de lanzar

- **A1: `ss10_r` frente a `octava` → se cumple lo predicho en 2 de 2 bloques**
  - campo sin ruido (se predijo "supera"): **supera** — 90.1 frente a 81.2 (+8.9; 237/47, p = 1.1e-31); choques 4.0 frente a 9.3 (52/179, p = 1.6e-17)
  - campo con ruido (se predijo "sustituye"): **supera** — 94.4 frente a 92.4 (+2.0; 45/24, p = 0.015); choques 2.1 frente a 2.2 (21/22, p = 1)
- **A2: `ss10_r` frente a `octava` → se cumple lo predicho en 4 de 4 bloques**
  - actuadores (se predijo "supera"): **supera** — 92.9 frente a 86.9 (+6.0; 88/24, p = 9e-10); choques 1.8 frente a 7.7 (16/87, p = 5.4e-13)
  - barro (se predijo "supera"): **supera** — 93.4 frente a 79.9 (+13.5; 164/20, p = 2.6e-29); choques 2.2 frente a 9.6 (21/109, p = 1.6e-15)
  - ladera (se predijo "supera"): **supera** — 82.6 frente a 69.1 (+13.6; 198/53, p = 7.2e-21); choques 6.7 frente a 18.5 (41/183, p = 1.3e-22)
  - ladera + actuadores (se predijo "supera"): **supera** — 78.7 frente a 67.1 (+11.6; 201/77, p = 6.2e-14); choques 7.7 frente a 20.2 (50/200, p = 2e-22)
- **A3: `ss10_r` frente a `octava` → se cumple lo predicho en 2 de 2 bloques**
  - propio sin ruido (se predijo "no sustituye"): **no sustituye** — 91.1 frente a 91.5 (-0.4; 78/87, p = 0.53); choques 2.1 frente a 1.2 (49/27, p = 0.015)
  - propio con ruido (se predijo "no sustituye"): **no sustituye** — 91.2 frente a 91.5 (-0.4; 71/79, p = 0.57); choques 2.8 frente a 1.6 (57/27, p = 0.0014)
- **A4: `ss10_r` frente a `cp10_v4a` → se cumple lo predicho en 2 de 2 bloques**
  - campo sin ruido (se predijo "sustituye"): **sustituye** — 90.1 frente a 90.0 (+0.1; 89/87, p = 0.94); choques 4.0 frente a 6.9 (39/108, p = 1.1e-08)
  - campo con ruido (se predijo "sustituye"): **sustituye** — 94.4 frente a 93.0 (+1.4; 38/23, p = 0.072); choques 2.1 frente a 4.0 (16/39, p = 0.0027)
- **A5: `octava` frente a `clasico` → se cumple lo predicho en 8 de 8 bloques**
  - propio sin ruido (se predijo "supera"): **supera** — 91.5 frente a 43.6 (+47.9; 1034/9, p = 8.3e-293); choques 1.2 frente a 48.1 (1/1126, p = 0)
  - propio con ruido (se predijo "supera"): **supera** — 91.5 frente a 43.0 (+48.5; 1047/9, p = 1.1e-296); choques 1.6 frente a 48.2 (8/1126, p = 0)
  - campo sin ruido (se predijo "supera"): **supera** — 81.2 frente a 46.5 (+34.7; 814/72, p = 5.9e-160); choques 9.3 frente a 45.8 (58/933, p = 4.7e-204)
  - campo con ruido (se predijo "supera"): **supera** — 92.4 frente a 45.6 (+46.8; 506/5, p = 8.6e-143); choques 2.2 frente a 46.7 (6/540, p = 3.1e-151)
  - actuadores (se predijo "supera"): **supera** — 86.9 frente a 46.4 (+40.6; 449/15, p = 2.6e-112); choques 7.7 frente a 47.7 (12/492, p = 1.9e-128)
  - barro (se predijo "supera"): **supera** — 79.9 frente a 49.1 (+30.8; 365/35, p = 2.1e-70); choques 9.6 frente a 45.2 (21/448, p = 2.1e-105)
  - ladera (se predijo "supera"): **supera** — 69.1 frente a 43.6 (+25.4; 361/89, p = 6.7e-40); choques 18.5 frente a 49.5 (66/438, p = 2.2e-68)
  - ladera + actuadores (se predijo "supera"): **supera** — 67.1 frente a 42.7 (+24.4; 350/89, p = 1.2e-37); choques 20.2 frente a 50.0 (73/431, p = 8.1e-63)
- **A6: `ss10_r` frente a `clasico` → se cumple lo predicho en 8 de 8 bloques**
  - propio sin ruido (se predijo "supera"): **supera** — 91.1 frente a 43.6 (+47.5; 1034/18, p = 1.4e-278); choques 2.1 frente a 48.1 (10/1113, p = 0)
  - propio con ruido (se predijo "supera"): **supera** — 91.2 frente a 43.0 (+48.1; 1050/20, p = 2.1e-280); choques 2.8 frente a 48.2 (16/1104, p = 0)
  - campo sin ruido (se predijo "supera"): **supera** — 90.1 frente a 46.5 (+43.6; 966/34, p = 3.7e-238); choques 4.0 frente a 45.8 (25/1027, p = 7.3e-267)
  - campo con ruido (se predijo "supera"): **supera** — 94.4 frente a 45.6 (+48.8; 532/10, p = 7.9e-143); choques 2.1 frente a 46.7 (6/541, p = 1.6e-151)
  - actuadores (se predijo "supera"): **supera** — 92.9 frente a 46.4 (+46.5; 513/15, p = 1e-130); choques 1.8 frente a 47.7 (4/555, p = 4.3e-159)
  - barro (se predijo "supera"): **supera** — 93.4 frente a 49.1 (+44.3; 486/12, p = 1.1e-126); choques 2.2 frente a 45.2 (5/520, p = 6e-147)
  - ladera (se predijo "supera"): **supera** — 82.6 frente a 43.6 (+39.0; 460/43, p = 3.2e-89); choques 6.7 frente a 49.5 (26/540, p = 4.5e-126)
  - ladera + actuadores (se predijo "supera"): **supera** — 78.7 frente a 42.7 (+36.0; 454/69, p = 1.7e-70); choques 7.7 frente a 50.0 (34/542, p = 7.7e-119)

## La regla de parar: `ss10_r` frente a `sr_ss10` (descriptivo)

- propio sin ruido: completa 91.1 frente a 93.0 (0/42, p = 4.5e-13); choca en imposibles 6.9 frente a 25.8 (0/49, p = 3.6e-15)
- propio con ruido: completa 91.2 frente a 93.2 (0/43, p = 2.3e-13); choca en imposibles 8.8 frente a 29.6 (0/54, p = 1.1e-16)
- campo sin ruido: completa 90.1 frente a 92.7 (0/56, p = 2.8e-17); choca en imposibles 10.8 frente a 35.8 (0/65, p = 5.4e-20)
- campo con ruido: completa 94.4 frente a 96.2 (0/19, p = 3.8e-06); choca en imposibles 10.8 frente a 34.6 (0/31, p = 9.3e-10)
- actuadores: completa 92.9 frente a 95.1 (0/24, p = 1.2e-07); choca en imposibles 6.9 frente a 30.8 (0/31, p = 9.3e-10)
- barro: completa 93.4 frente a 95.9 (0/27, p = 1.5e-08); choca en imposibles 8.5 frente a 35.4 (0/35, p = 5.8e-11)
- ladera: completa 82.6 frente a 90.5 (0/84, p = 1e-25); choca en imposibles 15.4 frente a 43.1 (2/38, p = 1.5e-09)
- ladera + actuadores: completa 78.7 frente a 88.5 (0/105, p = 4.9e-32); choca en imposibles 19.2 frente a 46.9 (3/39, p = 5.6e-09)
