# 10 · Rollout: imaginar antes de actuar

**Idea.** F_pert decide cada orden mirando solo el presente. Aquí, cada 0,5 s, el vehículo imagina en un **simulador interno** cómo acabaría la maniobra con varias políticas candidatas, y conduce con la que mejor acaba. El simulador interno solo usa lo que el vehículo conoce de verdad:
- el mapa del viñedo;
- el vehículo que estima el alumno de F_pert.

No conoce la dinámica no modelada.

**Por qué (11 nov 2026).**
- Estimar mejor el vehículo no sube el éxito: el límite está en la política (8 de noviembre).
- Las 10 repeticiones de F_pert fallan en escenarios distintos. Si en cada escenario se usara la que acierta, se completaría el 85 % de las maniobras posibles sin perturbaciones (83 % con las medias y 79 % con las máximas), frente al 58 % de una sola. Eligiendo entre 3 repeticiones, el 76 %.
- El modelo del mundo latente (experimento 04) prevé bien los choques, pero no sirvió para planificar: MPPI, con 2 s de horizonte, no ve el final de la maniobra. Aquí se imagina hasta el final con el modelo físico nominal, el mismo que usa la solución clásica.
- Es el **rollout** de Bertsekas (*Lessons from AlphaZero for Optimal, Model Predictive, and Adaptive Control*, 2022): una política entrenada fuera de línea se mejora en línea simulando. Con varias políticas base y un modelo exacto, el resultado nunca es peor que el de la mejor de ellas sola (propiedad de mejora del coste).

## Cómo funciona

Código: `rollout.py` y `simulador.py`.

1. Cada `cada` = 5 pasos (0,5 s), el simulador interno copia el estado del vehículo: posición, velocidad, volante y marcha.
2. Simula a la vez cada candidata hasta el final de la maniobra (como mucho 30 s):
   - las políticas E_pert de la reserva, la de la propia repetición primero, todas con la estimación del alumno;
   - (opcional) la propia con perturbaciones de la orden durante los 2 s siguientes;
   - parar y quedarse parado.
3. Puntúa cada final, en este orden:
   - éxito (gana el de más holgura a los límites);
   - tiempo agotado (gana el que acaba más cerca del objetivo);
   - choque (gana el que choca más tarde).

   Mantiene la candidata actual si no es peor que la mejor en más de 0,05.
4. Conduce con la elegida hasta la siguiente decisión, con la estimación del alumno actualizada en cada paso.

**Exactitud del simulador interno.** Sin dinámica no modelada, reproduce paso a paso el del examen (`tests/test_rollout.py`). Según la variante, el modelo es:
- **exacto**, con el vehículo real (oráculo) y nivel 0;
- **aproximado**, con la estimación del alumno;
- **erróneo**, con dinámica no modelada. Replanificar cada 0,5 s lo corrige en parte.

## Variantes

| Nombre | Reserva | Otras candidatas | Modelo interno |
|---|---|---|---|
| `todos` | las 10 E_pert | parar | vehículo estimado (desplegable) |
| `propio_ruido` | solo la propia | 8 perturbaciones + parar | vehículo estimado (desplegable) |
| `oraculo_todos` | las 10 E_pert | parar | vehículo real (techo) |

```bash
sbatch --array=0-9 --export=ALL,NAME=todos,SPEC="maestros=todos" cluster/rollout.sbatch
sbatch --array=0-9 --export=ALL,NAME=propio_ruido,SPEC="maestros=propio:ruido=8" cluster/rollout.sbatch
sbatch --array=0-9 --export=ALL,NAME=oraculo_todos,SPEC="maestros=todos:oraculo=1" cluster/rollout.sbatch
uv run python experiments/10_rollout/analizar.py todos
```

## Criterio (fijado antes de examinar)

- **Mejora** si supera a F_pert en éxito sobre factibles (Welch, p < 0,05) en algún nivel de dinámica no modelada sin empeorar en ninguno. La variante oráculo se compara con E_pert.
- **Secundarios:** choques, escenarios imposibles reconocidos (no chocar) y tiempo de cálculo por decisión, que debe caber en los 0,5 s entre decisiones.

## Segunda ronda (fijada el 11 nov, antes de ver la calibración)

Dos ideas para pasar del techo de la primera ronda:

1. **Una reserva mayor.** Además de las 10 E_pert, se añaden otros oráculos ya entrenados con la misma observación y la misma red: A-RMA (`E_pert_arma`), entrenamiento largo (`E_pert_largo`), los suaves reajustados (`E_pert_suave_ft`, `E_pert_suave2_ft`), el del camino con margen (`E_pert_margen`) y E sin perturbaciones. Si en cada escenario se usara la que acierta, con las 10 E_pert se completaría el 84 % del examen sin perturbaciones; con 70 políticas, el 90 %.
2. **Imaginar varios vehículos** (`hipotesis=4`). Cada candidata se simula con el vehículo nominal y con 4 dinámicas no modeladas sorteadas al empezar el episodio, del nivel de entrenamiento (0,5). Se puntúa con la media. Busca maniobras que salgan bien aunque el vehículo no sea exactamente el estimado.

| Nombre | Reserva | Hipótesis |
|---|---|---|
| `todos` (referencia) | 10 E_pert | no |
| `todos_hip` | 10 E_pert | 4 + la nominal |
| `grande` | 10 E_pert + A-RMA + largo + suave_ft (40) | no |
| `enorme` | las 40 + suave2_ft + margen + E (70) | no |

- **Regla de elección.** Se elige en la biblioteca de entrenamiento (400 escenarios, nivel 0,5, semillas 0–2; `RAIZ=runs/rollout_calib`). Entre las variantes con una decisión media de 500 ms o menos, gana la de más éxito. Si alguna más barata queda a menos de 1 punto de ella, se elige la más barata. Si gana `todos`, no hay examen nuevo.
- **Criterio en el examen:** la elegida mejora si supera a `todos` en éxito sobre factibles (Welch, p < 0,05) en algún nivel sin empeorar en ninguno.

**Calibración (11 nov; biblioteca, nivel 0,5, semillas 0–2).** F_pert solo completa el 70,2 %.

| Variante | Éxito | Choques | ms por decisión |
|---|---|---|---|
| `todos` | 76,4 % | 5,2 % | 96 |
| `todos_hip` | 77,7 % | 2,6 % | 257 |
| `grande` | 80,6 % | 4,2 % | 171 |
| **`enorme`** | **82,5 %** | 3,8 % | 271 |

La regla elige `enorme`.

**Examen de `enorme` (10 semillas): cumple el criterio.** Supera a `todos` en los tres niveles.

| Nivel | F_pert | `todos` | `enorme` | p (frente a `todos`) | Choques de `enorme` |
|---|---|---|---|---|---|
| 0 | 58,1 % | 80,4 % | **84,9 %** | 2e-7 | 6,1 % |
| 0,5 | 57,9 % | 76,8 % | **79,9 %** | 4e-5 | 7,6 % |
| 1 | 53,2 % | 71,7 % | **74,7 %** | 2e-5 | 8,2 % |

Cada decisión tarda unos 270 ms.

## Resultados de la primera ronda (10 semillas)

| Variante | Nivel 0 | Nivel 0,5 | Nivel 1 | Choques (nivel 0) |
|---|---|---|---|---|
| F_pert | 58,1 % | 57,9 % | 53,2 % | 39,5 % |
| `propio_ruido` | 57,9 % | 56,3 % | 51,8 % | 5,6 % |
| `todos` | 80,4 % | 76,8 % | 71,7 % | 5,4 % |
| `todos_sin_parar` | 82,6 % | 78,9 % | 74,0 % | 21,1 % |
| `oraculo_todos` (frente a E_pert: 57,1 / 57,6 / 53,8 %) | 84,4 % | 82,0 % | 75,7 % | 0,0 % |

`todos` cumple el criterio en los tres niveles (Welch frente a F_pert, p < 0,0003).

## Advertencias

- `todos` usa las 10 políticas en todas sus repeticiones. Sus 10 repeticiones solo cambian el alumno que estima y la política por defecto, así que su dispersión subestima la variabilidad real. Las repeticiones de `propio_ruido` sí son independientes.
- Antes del examen completo se hizo una prueba local de `todos` (semilla 0, nivel 0, en el examen) con los ajustes ya fijados: decisión cada 5 pasos, horizonte de 300 y histéresis de 0,05. No se cambió nada tras verla.
