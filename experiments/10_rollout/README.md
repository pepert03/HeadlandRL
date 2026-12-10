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

## Tercera ronda: 70 políticas imaginando varios vehículos (fijada el 12 nov, antes de lanzar)

`enorme_hip` combina la reserva de 70 políticas con `hipotesis=4`. Simular las 70 con 5 vehículos cada una no cabe en 500 ms, así que se hace en dos pasos (`filtro=8`):
1. Las 70 políticas y parar, con el vehículo estimado (como `enorme`).
2. Las 8 mejores, la actual y parar, también con 4 dinámicas no modeladas sorteadas al empezar el episodio (nivel 0,5). Solo esas son elegibles, y su nota es la media de las 5 simulaciones.

- **Ajustes fijados de antemano:** 8 finalistas y 4 hipótesis. Si la decisión media pasa de 500 ms, solo se reduce el número de finalistas, sin mirar resultados.
- **Criterio:** mejora si supera a `enorme` en éxito sobre factibles (Welch, p < 0,05) en algún nivel sin empeorar en ninguno. Secundario: choques.
- Se mide también en la biblioteca (nivel 0,5, semillas 0–2), para compararla con la calibración de la segunda ronda.

```bash
sbatch --array=0-9 --export=ALL,NAME=enorme_hip,SPEC="maestros=todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E:hipotesis=4:filtro=8" cluster/rollout.sbatch
```

**Resultado (12 nov, 10 semillas): cumple el criterio.** Supera a `enorme` con perturbaciones medias y máximas, y sin ellas no empeora de forma significativa. Cada decisión tarda unos 420 ms.

| Nivel | `enorme` | `enorme_hip` | p | Choques: `enorme` → `enorme_hip` | Imposibles reconocidos |
|---|---|---|---|---|---|
| 0 | 84,9 % | 84,4 % | 0,38 | 6,1 % → 5,2 % | 87,6 % → 91,4 % |
| 0,5 | 79,9 % | **81,1 %** | 0,047 | 7,6 % → **5,1 %** (p = 0,010) | 84,8 % → **91,0 %** |
| 1 | 74,7 % | **76,7 %** | 0,0006 | 8,2 % → **6,2 %** (p = 0,029) | 85,9 % → **93,1 %** |

- En la biblioteca había salido medio punto por debajo de `enorme` (82,0 % frente a 82,5 %), con menos choques (2,9 % frente a 3,8 %). La ventaja en el examen está sobre todo en el nivel 1, más allá del entrenamiento.
- Tres tareas del examen fallaron por un error de disco del CESGA ("Permission denied" al lanzar `uv`) y se relanzaron sin cambios.

## Cuarta ronda: identificar el vehículo mientras conduce (fijada el 12 nov, antes de calibrar)

**Diagnóstico** (biblioteca, 10 políticas, 3 semillas). ¿Cuánto vale imaginar con el vehículo correcto? Opción `modelo`, que cambia solo el simulador interno:

| Simulador interno | Las políticas reciben | Nivel 0 | Choques | Nivel 0,5 | Choques |
|---|---|---|---|---|---|
| vehículo del alumno (`todos`) | estimación del alumno | 80,7 % | 3,9 % | 76,4 % | 5,2 % |
| vehículo real (`modelo=real`) | estimación del alumno | 82,2 % | 0,1 % | 79,6 % | 1,5 % |
| vehículo real y su dinámica no modelada (`modelo=real_un`) | estimación del alumno | – | – | 79,8 % | 0,1 % |
| vehículo real (`oraculo=1`) | vehículo real | 83,8 % | 0,0 % | 79,8 % | 1,3 % |

Imaginar con el vehículo correcto vale de 1,5 a 3,2 puntos y casi elimina los choques. Que también lo reciban las políticas solo ayuda sin perturbaciones (+1,6).

**Identificación** (`identificador.py`). Un filtro de partículas: cada partícula es un vehículo posible, con 4 parámetros del vehículo y 6 de la dinámica no modelada.
- En cada paso compara lo que habría hecho cada partícula con lo que hizo el vehículo, con las mismas ecuaciones que el entorno. Con el vehículo real, la predicción es exacta: `tests/test_rollout.py`.
- Antes de cada decisión mueve las partículas con Metropolis-Hastings sobre todo lo visto (resample-move).
- El subviraje no se distingue de la batalla con el movimiento, así que se estima la batalla efectiva, L / (1 − subviraje).
- La tolerancia del modelo se eligió con F_pert conduciendo 30 escenarios de la biblioteca: con la 3 veces menor acierta más tarde.

Error de la estimación (0 = exacto, 1 = todo el rango de entrenamiento), alumno → filtro:

| Nivel | Retardos y giro máximo, a los 3 s | A los 10 s | Batalla efectiva, a los 3 s | A los 10 s |
|---|---|---|---|---|
| 0 | 0,05 → 0,04 | 0,11 → **0,02** | 0,14 → 0,06 | 0,13 → **0,03** |
| 0,5 | 0,06 → 0,07 | 0,10 → **0,04** | 0,15 → 0,11 | 0,18 → **0,05** |
| 1 | 0,08 → 0,07 | 0,11 → **0,04** | 0,26 → 0,15 | 0,28 → **0,09** |

- El alumno solo ve los últimos 3,2 s y su error sube con el tiempo. El filtro acumula todo lo visto y su error baja.
- El alumno es mejor estimando el giro máximo durante los primeros segundos.

**Variantes** (reserva de 70 políticas, como `enorme`):

| Nombre | Simulador interno | Las políticas reciben |
|---|---|---|
| `enorme_mapa` | el vehículo más probable según el filtro | estimación del alumno |
| `enorme_filtro` | el más probable y 4 muestras del filtro (dos pasos, 8 finalistas, como `enorme_hip`) | estimación del alumno |
| `enorme_filtro_mu` | como `enorme_filtro` | media del filtro |

- **Regla de elección** (biblioteca, semillas 0–2, niveles 0 y 0,5): se usa la media de los dos niveles, porque según el diagnóstico la identificación vale distinto en cada uno. Entre las variantes con una decisión media de 500 ms o menos, gana la de más éxito; si una más barata queda a menos de 1 punto, se elige la más barata. Si ninguna supera a `enorme_hip`, no hay examen nuevo. Si una pasa de 500 ms, se repite con 256 partículas sin mirar su éxito.
- **Criterio en el examen:** la elegida mejora si supera a `enorme_hip` en éxito sobre factibles (Welch, p < 0,05) en algún nivel sin empeorar en ninguno. Secundarios: choques y error de la estimación del vehículo (`err_filtro`, `err_alumno` en `episodes.csv`).
- Antes de lanzar se aceleró el simulador interno (mismas operaciones con menos llamadas a numpy). Reproduce bit a bit la versión anterior y la calibración de `todos_hip`.

```bash
R=todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E
sbatch --array=0-2 --export=ALL,NAME=enorme_filtro,SPEC="maestros=$R:modelo=filtro:hipotesis=4:filtro=8",RAIZ=runs/rollout_calib,EVAL=data/eval/selector_lib_v1.json,LEVELS="0 0.5" cluster/rollout.sbatch
```

**Calibración (12 nov; biblioteca, semillas 0–2).** Las tres variantes caben en 500 ms.

| Variante | Nivel 0 | Nivel 0,5 | Media | Choques (0 / 0,5) | ms por decisión |
|---|---|---|---|---|---|
| `enorme_hip` (referencia) | 85,0 % | 82,0 % | 83,5 % | 2,1 % / 2,9 % | 418 |
| `enorme_mapa` | 85,8 % | 82,8 % | 84,3 % | 0,6 % / 0,8 % | 285 |
| `enorme_filtro` | 86,8 % | 84,1 % | **85,4 %** | 0,9 % / 0,5 % | 478 |
| `enorme_filtro_mu` | 86,4 % | 83,5 % | 85,0 % | 1,0 % / 0,3 % | 413 |

- La de más éxito es `enorme_filtro`. `enorme_filtro_mu` queda a 0,46 puntos y es más barata, así que **la regla elige `enorme_filtro_mu`**. Las dos hacen el mismo cálculo; la diferencia de tiempo seguramente se debe a la velocidad de los nodos del CESGA. Se aplica la regla tal como se escribió.
- Supera a `enorme_hip` (85,0 % frente a 83,5 %): pasa al examen.
- Al final del episodio, el error de la estimación del filtro es 0,03, frente a 0,19–0,20 del alumno.
- Antes de la calibración hubo una prueba local con 10 políticas en 100 escenarios de la biblioteca (semilla 0, nivel 0,5), solo para buscar fallos. Resultados: `todos` 78 %, filtro con muestras 82 %, solo el más probable 79 %, vehículo real 83 %. No se cambió nada tras verla.

```bash
sbatch --array=0-9 --export=ALL,NAME=enorme_filtro_mu,SPEC="maestros=$R:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro" cluster/rollout.sbatch
uv run python experiments/10_rollout/analizar.py enorme_filtro_mu --contra enorme_hip
```

**Examen de `enorme_filtro_mu` (12 nov, 10 semillas): cumple el criterio en los tres niveles.**

| Nivel | F_pert | `enorme_hip` | **`enorme_filtro_mu`** | p | Choques: `enorme_hip` → filtro | Imposibles reconocidos |
|---|---|---|---|---|---|---|
| 0 | 58,1 % | 84,4 % | **89,0 %** | 1·10⁻⁷ | 5,2 % → **0,7 %** | 91,4 % → 100 % |
| 0,5 | 57,9 % | 81,1 % | **84,8 %** | 4·10⁻⁷ | 5,1 % → **0,3 %** | 91,0 % → 97,2 % |
| 1 | 53,2 % | 76,7 % | **80,5 %** | 6·10⁻⁷ | 6,2 % → **0,3 %** | 93,1 % → 96,6 % |

- **Gana sobre todo con vehículos nuevos**, donde el alumno estima peor:
  - éxito con dinámica fuera de distribución: 69 % → 79 % sin perturbaciones y 61 % → 74 % con las máximas;
  - error final de la estimación ahí: 0,39–0,42 del alumno frente a 0,06–0,08 del filtro.
- **También gana en los casos límite** sin perturbaciones (67 % → 76 %; solo 17 escenarios). Con perturbaciones máximas no mejora ni dentro de distribución ni en los casos límite.
- **Coste:**
  - más tiempo agotado con perturbaciones máximas (17,2 % → 19,5 %, p = 0,0009): para más a menudo en vez de arriesgarse;
  - 450–465 ms por decisión, dentro de los 500 ms.
- Al final del episodio, el error de la estimación del vehículo en todo el examen es 0,05–0,06 con el filtro, frente a 0,30–0,32 del alumno.
- Misma advertencia que en las rondas anteriores: las 10 semillas comparten las 70 políticas, así que su dispersión subestima la variabilidad real.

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

## Quinta ronda: maniobras de recuperación en vez de quedarse parado (fijada el 12 nov, antes de calibrar)

**Por qué.** Con `enorme_filtro_mu`, casi todos los fallos en escenarios posibles son tiempo agotado: en la biblioteca, 151 de 163 sin perturbaciones. En 135 de ellos el vehículo está parado más del 90 % del episodio, porque al empezar prevé que las 70 políticas fallarían.

**Techo** (biblioteca, semilla 0; escenarios atascados así; vehículo real en el simulador). Desde el estado inicial se imaginaron 18 maniobras: velocidad adelante o atrás, volante a un lado, recto o al otro, durante 1, 2 o 3 s. Cada una iba seguida de cada política. Escenarios resueltos:

| Nivel | Atascados | Sin maniobra | Las 18, 8 mejores políticas | Marcha atrás de 2–3 s (6), 8 mejores | Las 18, las 70 políticas |
|---|---|---|---|---|---|
| 0 | 45 | 3 | 30 | 28 | 35 |
| 0,5 | 58 | 4 | 41 | 38 | 46 |

Casi siempre basta retroceder 2–3 s y relanzar una política. Avanzar casi nunca ayuda. Retroceder 1 s se va casi entero en el cambio de marcha.

**Cómo** (`recup=1`). Si lo elegido sería parar, se imaginan además las maniobras, cada una seguida de las `recup_k` = 8 políticas con mejor nota desde el estado actual. La evaluación es la de siempre: el vehículo más probable y después 4 muestras del filtro para las finalistas. Si alguna supera a parar (con la histéresis de siempre), se ejecuta la maniobra y después su política, replanificando cada 0,5 s como siempre. Lo imaginado coincide con lo ejecutado: `test_recuperacion_imaginada_igual_que_ejecutada`.

| Nombre | Base | Maniobras |
|---|---|---|
| `recup_todas` | `enorme_filtro_mu` | las 18 (`maniobras=todas`) |
| `recup_atras` | `enorme_filtro_mu` | marcha atrás de 2 o 3 s, 6 (`maniobras=atras23`) |

- **Regla de elección** (como en la cuarta ronda): biblioteca, semillas 0–2, media de los niveles 0 y 0,5. Entre las de 500 ms o menos, la de más éxito; si una más barata queda a menos de 1 punto, la más barata. Si ninguna supera a `enorme_filtro_mu` (85,0 %), no hay examen. Si alguna pasa de 500 ms, se repite con `recup_cada=2` (buscar recuperaciones como mucho cada 1 s mientras siga parado) sin mirar su éxito.
- **Criterio en el examen:** mejora si supera a `enorme_filtro_mu` en éxito sobre factibles (Welch, p < 0,05) en algún nivel sin empeorar en ninguno. Secundarios: choques y tiempo agotado.

**Calibración (12 nov; biblioteca, semillas 0–2):**

| Variante | Nivel 0 | Nivel 0,5 | Media | Choques | Parado | ms por decisión |
|---|---|---|---|---|---|---|
| `enorme_filtro_mu` (referencia) | 86,4 % | 83,5 % | 85,0 % | 1,0 % / 0,3 % | 13–15 % | 413 |
| `recup_todas` | 95,8 % | 93,5 % | **94,6 %** | 0 % | 3–4 % | 475 |
| `recup_atras` | 94,8 % | 92,8 % | 93,8 % | 0 % | 4–5 % | 475 |

- La regla elige **`recup_atras`**: queda a 0,87 puntos de la mejor y es algo más barata (tiempos casi iguales). Supera a la referencia por casi 9 puntos y pasa al examen.
- **Advertencia:** desde que las políticas reciben la estimación del filtro (`mu_pol=filtro`), las semillas apenas difieren. Solo cambian el orden de la reserva y la política con la que se empieza, así que dan resultados casi idénticos. Las p del examen entre semillas hay que leerlas con eso en mente: miden poco más que la variación entre escenarios de un mismo sistema.

```bash
sbatch --array=0-9 --export=ALL,NAME=recup_atras,SPEC="maestros=$R:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro:recup=1:maniobras=atras23" cluster/rollout.sbatch
```

**Examen de `recup_atras` (12 nov, 10 semillas): cumple el criterio en los tres niveles.**

| Nivel | `enorme_filtro_mu` | **`recup_atras`** | Escenarios, semilla 0: gana / pierde (McNemar) | Choques | Tiempo agotado | Imposibles reconocidos |
|---|---|---|---|---|---|---|
| 0 | 89,0 % | **95,2 %** | 18 / 1 (p = 8·10⁻⁵) | 0,7 % → 0,3 % | 10,3 % → 4,4 % | 100 % → 100 % |
| 0,5 | 84,8 % | **92,0 %** | 20 / 1 (p = 2·10⁻⁵) | 0,3 % → 0,6 % | 15,2 % → 8,0 % | 97,2 % → 93,8 % |
| 1 | 80,5 % | **87,5 %** | 19 / 0 (p = 4·10⁻⁶) | 0,3 % → 0,3 % | 19,5 % → 12,5 % | 96,6 % → 96,6 % |

- Las p de Welch entre semillas (10⁻²¹–10⁻²⁷) no son informativas, porque las semillas son casi idénticas (ver la advertencia de la calibración). Por eso se da la prueba por pares sobre los escenarios.
- **Coste:** con perturbaciones medias, en 2 escenarios imposibles la maniobra de recuperación acabó en choque. Cada decisión tarda unos 465 ms.
- La tarea de la semilla 4 falló por el error de disco del CESGA ("Permission denied" al lanzar `uv`) y se relanzó sin cambios para los niveles 0,5 y 1.

## Sexta ronda: abaratar y afinar el planificador (fijada el 17 nov, antes de lanzar)

El examen de robustez (experimento 11) dejó tres puntos débiles medidos: cada decisión tarda 495–520 ms (el límite es 500), con dinámica desconocida vuelven los choques (3,8 %) y unos 6 puntos del resultado son maniobras de más de 5 tramos. Las opciones nuevas están todas apagadas por defecto: el planificador de la quinta ronda no cambia.

| Variante | Opciones | Qué hace |
|---|---|---|
| `perezoso05`, `perezoso10` | `perezoso=0.05` / `0.1` | Si lo que se está haciendo sigue acabando bien con **todos** los vehículos imaginados y con esa holgura, no se imagina ninguna otra candidata. |
| `guardia05`, `guardia10` | `propia=<red destilada de 64>:perezoso=…` | Conduce la red destilada (experimento 12); el planificador solo interviene cuando la maniobra imaginada de la red no acaba bien. |
| `prudente` | `prudente=1` | Cada candidata se puntúa con su peor vehículo imaginado, no con la media. |
| `tramos` | `tramos=5` | Un éxito con más de 5 tramos vale 0,5 menos (sigue valiendo más que no llegar). |
| `tramos_w` | `tramos=5:w_cambio=0.03` | Además, cada cambio de marcha resta 0,03: a igualdad gana la maniobra más corta. |
| `bombilla` | `tramos=5:w_cambio=0.03:inicio=1` | Además, en la primera decisión se prueba abrirse hacia el lado contrario (1,5, 2,5 o 3,5 s) y seguir con cada una de las 8 mejores políticas. |

**Calibración:** los 400 escenarios de la biblioteca de entrenamiento (`selector_lib_v1.json`), con dinámica no modelada de nivel 0,5 y 1, alumno de la repetición 0. Referencia: la quinta ronda en esos mismos escenarios.

**Reglas de elección** (con la media de los dos niveles):
- **Abaratar** (`perezoso`, `guardia`): vale la variante que completa como mucho 1 punto menos que la referencia y no choca más de 0,5 puntos más. Entre las que valen, la de menos tiempo por decisión.
- **Prudente:** se adopta si completa como mucho 1 punto menos que la referencia.
- **Tramos:** entre `tramos`, `tramos_w` y `bombilla`, la que más maniobras completa con 5 tramos o menos, siempre que el total no baje más de 1 punto.

**Examen** (solo de las elegidas, en `eval_set_v2`: sin perturbaciones, medias, máximas y medias con ruido y dinámica desconocida). Criterios:
- **Abaratar:** mismo éxito que la quinta ronda (±1 punto) con menos de la mitad de tiempo por decisión; para `guardia`, menos de 100 ms de media.
- **Prudente:** choques con ruido y dinámica desconocida a la mitad o menos (hoy 3,8 %) sin perder más de 1 punto.
- **Tramos:** sube el éxito con 5 tramos o menos (hoy 87,4 % con perturbaciones medias) sin que baje el total.

```bash
sbatch --array=0-8 --export=ALL,TAREAS=cluster/tareas/calib2.txt cluster/lote.sbatch
```

### Residuo autosupervisado (17 nov, fijado antes de examinar)

El filtro solo identifica los efectos que conoce. Con `residuo=1`, el simulador interno añade además lo que el mejor vehículo del filtro **no** explica del movimiento. Se aprende sin etiquetas, del error de predicción a un paso durante el propio episodio (`FiltroVehiculo.residuo`): una corrección cinemática de primer orden con 7 coeficientes (avanzar más o menos de lo que marcan las ruedas, deslizarse de lado, derivar en una dirección fija, girar con el volante recto, girar más o menos de lo que toca y desviarse siempre al mismo lado). Es una regresión lineal bayesiana que parte de cero: con pocos datos o mucho ruido, la corrección se queda cerca de cero. Las anchuras a priori se fijaron de antemano y no se han ajustado a nada.

Comprobación en campo abierto (`tests/test_tanda3.py`): con el vehículo avanzando un 12 % más de lo que marcan las ruedas, el error al predecir 6 s en lazo abierto baja de 0,39 m a 0,01 m; con todos los efectos reservados a la vez, de 0,55 m a 0,13 m; sin ninguno, la corrección es cero.

- **Calibración** (biblioteca, niveles 0,5 y 1): no debe estropear lo que ya funciona. Vale si completa como mucho 1 punto menos que la quinta ronda.
- **Examen** (`eval_set_v2`). Criterio: recuperar al menos la mitad de lo que se pierde con dinámica desconocida (hoy 93,7 % → 90,2 %, y 89,1 % con ruido además) y que los choques bajen del 1 %.

```bash
sbatch --array=0-1 --export=ALL,TAREAS=cluster/tareas/tanda3.txt cluster/lote.sbatch
```

### Séptima ronda: juntar lo que ha funcionado (fijada el 17 nov, antes de lanzar)

De la sexta ronda y del residuo han pasado sus reglas tres cosas: el planificador perezoso (mismo éxito en un tercio del tiempo), preferir maniobras cortas con apertura (+2 puntos con 5 tramos o menos) y la corrección aprendida mientras conduce (+3,3 puntos con ruido y dinámica desconocida). Aquí se prueban juntas:

- `septima`: `perezoso=0.05:tramos=5:w_cambio=0.03:inicio=1:residuo=1`, con las 70 políticas.
- `septima35`: lo mismo con 35 políticas al azar (`sub=s1n35`), porque con 35 la quinta ronda daba lo mismo que con 70.

**Calibración** (biblioteca, niveles 0,5 y 1): vale si completa como mucho 1 punto menos que la quinta ronda y no choca más de 0,5 puntos más.
**Examen** (`eval_set_v2`, las seis condiciones). Criterio para adoptarla como mejor modelo: no perder más de 1 punto en ninguna condición frente a la quinta ronda, ganar con ruido y dinámica desconocida, y tardar menos de la mitad.

```bash
sbatch --array=0-3 --export=ALL,TAREAS=cluster/tareas/septima.txt cluster/lote.sbatch
```

**Resultado y decisión (17 nov).** La calibración se cumplió (91,4 % frente al 90,9 % de la quinta ronda, sin choques, 251 ms). En el examen, media de las seis condiciones, quinta → séptima: completadas 92,0 % → 92,5 %; con 5 tramos o menos 85,6 % → 88,9 %; choques 1,1 % → 0,7 %; tiempo por decisión 497 → 260 ms. Del criterio se cumplen dos de tres puntos: no pierde más de 1 punto en ninguna condición (la peor, 0,9) y gana con ruido y dinámica desconocida (+2,0, p = 0,09); el tiempo queda en el 52 % y no por debajo del 50 %. `septima35` no vale (pierde 1,7 puntos sin perturbaciones, p = 0,004).

**Se adopta como mejor modelo**, por decisión del autor y sabiendo que el punto del tiempo no se cumple del todo. Su especificación completa:

```
maestros=todos+E_pert_arma+E_pert_largo+E_pert_suave_ft+E_pert_suave2_ft+E_pert_margen+E:modelo=filtro:hipotesis=4:filtro=8:mu_pol=filtro:recup=1:maniobras=atras23:perezoso=0.05:tramos=5:w_cambio=0.03:inicio=1:residuo=1
```

En `experiments/11_robustez/examen.sh` es el modelo `septima`; `mejor` sigue siendo la quinta ronda, para poder reproducir los resultados anteriores. Con un vehículo de otra velocidad hay que escalar `horizonte` (pasos que se imaginan): con la mitad de velocidad, `horizonte=600`.
