# Experimento 01: dinámica no modelada

Semillas: 10. Éxito (%), media ± desviación entre semillas.

## Robustez · régimen id

| Modelo | nivel 0 | nivel 0.5 | nivel 1 | caída 0→1 |
|---|---|---|---|---|
| D_pert | 58 ± 5 | 56 ± 3 | 54 ± 4 | 4 ± 5 |
| E_pert | 64 ± 8 | 63 ± 7 | 58 ± 7 | 5 ± 5 |
| E_lat (oráculo) | 51 ± 6 | 49 ± 5 | 45 ± 6 | 6 ± 7 |
| F_lat | 53 ± 5 | 52 ± 4 | 47 ± 5 | 7 ± 4 |
| F_lat-JEPA | 51 ± 7 | 50 ± 5 | 45 ± 5 | 6 ± 6 |
| F-JEPA (alumno con pert.) | 64 ± 7 | 60 ± 4 | 54 ± 5 | 9 ± 2 |
| E | 63 ± 5 | 60 ± 6 | 54 ± 8 | 9 ± 4 |
| F | 65 ± 4 | 61 ± 3 | 54 ± 4 | 11 ± 3 |
| F-JEPA | 65 ± 5 | 61 ± 4 | 55 ± 4 | 11 ± 3 |
| D | 63 ± 4 | 59 ± 5 | 55 ± 6 | 8 ± 3 |
| F_pert | 65 ± 9 | 63 ± 6 | 60 ± 5 | 5 ± 5 |
| F_pert-JEPA | 65 ± 9 | 63 ± 7 | 61 ± 6 | 4 ± 4 |
| E_lat_sep (oráculo) | 46 ± 18 | 44 ± 16 | 39 ± 15 | 7 ± 8 |
| F_lat_sep | 51 ± 17 | 48 ± 16 | 43 ± 14 | 8 ± 4 |
| F_lat_sep-JEPA | 51 ± 18 | 48 ± 18 | 43 ± 16 | 8 ± 5 |

## Robustez · régimen ood_dynamics

| Modelo | nivel 0 | nivel 0.5 | nivel 1 | caída 0→1 |
|---|---|---|---|---|
| D_pert | 45 ± 7 | 43 ± 5 | 39 ± 4 | 6 ± 4 |
| E_pert | 55 ± 8 | 55 ± 8 | 46 ± 9 | 9 ± 4 |
| E_lat (oráculo) | 39 ± 5 | 39 ± 4 | 31 ± 5 | 7 ± 5 |
| F_lat | 39 ± 5 | 40 ± 5 | 35 ± 5 | 4 ± 6 |
| F_lat-JEPA | 42 ± 7 | 39 ± 5 | 34 ± 4 | 7 ± 5 |
| F-JEPA (alumno con pert.) | 51 ± 7 | 46 ± 6 | 39 ± 7 | 11 ± 5 |
| E | 51 ± 5 | 45 ± 6 | 36 ± 7 | 14 ± 4 |
| F | 52 ± 5 | 46 ± 7 | 40 ± 6 | 12 ± 5 |
| F-JEPA | 51 ± 6 | 46 ± 6 | 40 ± 7 | 11 ± 2 |
| D | 50 ± 8 | 47 ± 7 | 42 ± 6 | 8 ± 6 |
| F_pert | 56 ± 9 | 53 ± 7 | 46 ± 8 | 10 ± 5 |
| F_pert-JEPA | 55 ± 9 | 53 ± 8 | 46 ± 8 | 9 ± 5 |
| E_lat_sep (oráculo) | 39 ± 16 | 34 ± 15 | 28 ± 13 | 11 ± 7 |
| F_lat_sep | 41 ± 16 | 40 ± 16 | 33 ± 14 | 8 ± 5 |
| F_lat_sep-JEPA | 41 ± 17 | 37 ± 15 | 32 ± 14 | 9 ± 6 |

## Reajuste sin etiquetas (regímenes id + OOD dinámica)

| Alumno | Perturbación | antes | ronda 1 | ronda 2 | ronda 3 | mejora | semillas que mejoran |
|---|---|---|---|---|---|---|---|
| F_pert-JEPA | backlash_deg=3, delay_steps=3 | 48 ± 10 | 48 ± 10 | 48 ± 10 | 48 ± 10 | 0 ± 1 | 3/10 |
| F_pert-JEPA | slip_long=0.25, understeer=0.2 | 53 ± 4 | 53 ± 4 | 53 ± 4 | 52 ± 4 | -0 ± 0 | 0/10 |
| F_pert-JEPA | slope_bias_mps=0.2, deadband_mps=0.1 | 60 ± 8 | 60 ± 8 | 60 ± 8 | 60 ± 8 | 0 ± 1 | 3/10 |
| F_lat-JEPA | backlash_deg=3, delay_steps=3 | 35 ± 9 | 36 ± 9 | 36 ± 10 | 35 ± 10 | -0 ± 1 | 3/10 |
| F_lat-JEPA | slip_long=0.25, understeer=0.2 | 36 ± 5 | 36 ± 5 | 35 ± 5 | 36 ± 4 | 0 ± 2 | 3/10 |
| F_lat-JEPA | slope_bias_mps=0.2, deadband_mps=0.1 | 45 ± 5 | 46 ± 5 | 45 ± 5 | 46 ± 4 | 0 ± 2 | 4/10 |
| F_lat_sep-JEPA | backlash_deg=3, delay_steps=3 | 35 ± 13 | 35 ± 14 | 36 ± 13 | 35 ± 14 | 0 ± 2 | 3/10 |
| F_lat_sep-JEPA | slip_long=0.25, understeer=0.2 | 32 ± 13 | 32 ± 14 | 32 ± 13 | 32 ± 14 | 0 ± 1 | 3/10 |
| F_lat_sep-JEPA | slope_bias_mps=0.2, deadband_mps=0.1 | 43 ± 18 | 42 ± 18 | 43 ± 19 | 42 ± 19 | -1 ± 2 | 2/10 |
| F-JEPA | backlash_deg=3, delay_steps=3 | 43 ± 5 | 43 ± 5 | 42 ± 5 | 42 ± 5 | -1 ± 2 | 2/10 |
| F-JEPA | slip_long=0.25, understeer=0.2 | 46 ± 7 | 46 ± 7 | 45 ± 7 | 46 ± 7 | -0 ± 0 | 0/10 |
| F-JEPA | slope_bias_mps=0.2, deadband_mps=0.1 | 56 ± 5 | 57 ± 5 | 56 ± 5 | 56 ± 6 | -1 ± 1 | 2/10 |
