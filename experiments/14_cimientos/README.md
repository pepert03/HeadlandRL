# 14 · Cimientos: ¿el techo de una política sola es del método o del entrenamiento?

**Por qué (25 nov 2026).** La revisión del 25 de noviembre dejó tres dudas que condicionan la fase siguiente (modelo del mundo aprendido):

1. Una política sola se queda en el 58 %, con ±11 puntos entre repeticiones. Puede ser un límite del método o de cómo se entrena: 8 simuladores a la vez, 10 millones de pasos, y sin normalizar ni lo que la red recibe ni la recompensa.
2. La solución clásica con la que se compara (43–66 %) no recibe ni el filtro ni el simulador interno. No se sabe si las políticas aprendidas hacen falta o si bastaría imaginar con candidatas clásicas.
3. Todo se mide en nuestro simulador.

Este experimento ataca las tres, por ese orden. **Los criterios están fijados antes de entrenar o examinar nada.**

## Parte A · Entrenar bien una política

### Qué puede estar fallando (leído en `scripts/train.py`)

- **Entradas sin normalizar.** La política recibe posiciones en metros (de −10 a 20) junto a números entre 0 y 1. Las neuronas de la primera capa (tanh) se saturan con las entradas grandes.
- **Recompensa sin normalizar.** Completar la maniobra vale +100 y chocar hasta −60. El error del crítico es enorme al principio, y el recorte del gradiente (`max_grad_norm: 0.5`) se aplica a política y crítico **juntos**: mientras el crítico se equivoca mucho, el paso de la política se encoge en la misma proporción.
- **Pocos datos por actualización.** 8 simuladores × 1 024 pasos = 8 192 muestras, en lotes de 256.
- **La red ancha salió peor** (E_pert_grande, 46 %). Es lo que se publica de PPO al ensanchar sin normalización por capas ni bajar el paso de aprendizaje [CHAIN, en `docs/estado_del_arte.md`].

### Variantes

Todas parten de `E_pert_val` (el oráculo con las correcciones del 17 de noviembre) y solo cambian lo indicado. 10 repeticiones cada una.

| Condición | Qué cambia | Coste frente a E_pert_val |
|---|---|---|
| `E_pert_val` | Nada: referencia (ya entrenada) | ×1 |
| `E_pert_norm` | Entradas escaladas a [−1, 1] con los límites conocidos de cada una, y recompensa normalizada | ×1 |
| `E_pert_norm_ln` | Lo anterior + normalización por capas (LayerNorm) en política y crítico | ×1 |
| `E_pert_lote` | `E_pert_norm` + 4 veces más datos: 32 simuladores, lotes de 1 024 y 40 millones de pasos (mismo número de actualizaciones) | ×4 |
| `E_pert_lote_ancha` | `E_pert_lote` + LayerNorm + red de 256 neuronas por capa con la mitad de paso de aprendizaje | ×4 y red mayor |

Cómo está hecho:

- **Escalado de entradas** (`ppo.norm_obs`): una capa fija al principio de la red (`headland_rl.redes.ObsScaler`), sin estadísticas que aprender. El modelo guardado la lleva dentro, así que el examen no cambia.
- **Recompensa normalizada** (`norm_reward`): `VecNormalize` de SB3 solo sobre la recompensa. Solo afecta al entrenamiento.
- **LayerNorm** (`ppo.layer_norm`): `headland_rl.redes.ActorCriticLN`.
- Con las tres opciones apagadas, el entrenamiento es exactamente el de siempre.

### Examen y criterio (fijados el 25 nov 2026, antes de entrenar)

- **Examen:** `eval_set_v2` (600 escenarios, 541 posibles), perturbaciones medias (condición `base` de `experiments/11_robustez/examen.sh`), como oráculo (recibe el vehículo real). Secundario: sin perturbaciones y con las máximas.
- **Medida principal:** maniobras posibles completadas, media de las 10 repeticiones.
- **"Sube el techo":** una variante supera a `E_pert_val` en al menos **5 puntos** con p < 0,05 (t de Welch entre repeticiones).
- **"Es más fiable":** su dispersión entre repeticiones es como mucho **la mitad** de la de `E_pert_val` y ninguna repetición baja del 40 %.
- **Qué se adopta:** la variante más barata que cumpla "sube el techo" pasa a ser la receta de entrenamiento de las vías siguientes. Si solo cumple "es más fiable", se adopta igualmente por ese motivo y se dice así.
- **Si ninguna cumple:** el techo no viene de estas cuatro cosas. Se informa como resultado negativo y no se prueban más variantes sobre este examen.
- **Se informa también:** media intercuartílica con intervalo por remuestreo, choques, tramos, brusquedad del volante y cuántas repeticiones terminan el currículo.
- **No se ajusta nada con el examen:** las cuatro variantes y sus valores quedan fijados aquí.

### Qué viene después según el resultado

*(Resultado, 26 nov: `E_pert_lote` y `E_pert_norm` no sirven para esta comparación por el escalado de las entradas; su versión limpia, `E_pert_gan_lote` frente a `E_pert_gan`, sí mejora: +9,8 puntos.)*

- Si `E_pert_lote` mejora a `E_pert_norm`: merece la pena un entorno de entrenamiento por lotes sobre `SimLote` (20.000–75.000 pasos/s en un núcleo, frente a ~3.850 con 9), para entrenar con cien veces más datos.
- Las políticas nuevas no caben tal cual en la reserva del experimento 10: `Actores` (en `experiments/10_rollout/simulador.py`) supone la red de siempre. Habría que añadirle el escalado y el LayerNorm.

### Enmienda del 25 nov (antes de que exista ningún examen)

**Qué se vio en los registros de entrenamiento**, con las cuatro variantes a medio entrenar:

- `E_pert_norm` y `E_pert_norm_ln` **se atascan en las 20 repeticiones**: a los 5–6 millones de pasos el currículo sigue entre el 22 % y el 28 % de la maniobra. La referencia lo termina hacia los 3 millones.
- La causa inmediata es que **la exploración se colapsa**. Repetición 0 (KL = cuánto cambia la política en una actualización; dispersión = cuánto varía las órdenes para explorar):

  | | KL por actualización | Dispersión de las órdenes |
  |---|---|---|
  | `E_pert_val` (referencia) | 0,014 → 0,10 | 0,33 → 0,21 |
  | `E_pert_norm` | 0,017 → más de 1 | 0,22 → **0,01** |
  | `E_pert_norm_ln` | 0,08 → más de 3 | 0,10 → **0,00** |
  | `E_pert_lote` (4 veces más datos) | 0,012 → 0,015 | 0,22 → 0,17 |
  | `E_pert_lote_ancha` (al 12 % del entrenamiento) | 0,018 → 0,067 | 0,32 → 0,16 |

- **Interpretación.** Sin normalizar, el gradiente del crítico, enorme, encogía de rebote el paso de la política. El paso de aprendizaje de siempre (3·10⁻⁴) solo funcionaba gracias a ese freno accidental. Al normalizar la recompensa el freno desaparece y, con lotes de 256, la política se mueve demasiado en cada actualización. Con lotes de 1 024 (`E_pert_lote`) no pasa.

**Qué se añade.** Tres variantes iguales a las anteriores más un paso de aprendizaje que se adapta para que cada actualización mueva la política una KL de 0,01 (`kl_adaptativo: 0.01`; `KLAdaptativo` en `scripts/train.py`). Es la regla y el valor por defecto de RSL-RL / legged_gym, sin ajustar a nada nuestro:

| Condición | Qué es |
|---|---|
| `E_pert_norm_kl` | `E_pert_norm` + paso adaptado |
| `E_pert_norm_ln_kl` | `E_pert_norm_ln` + paso adaptado |
| `E_pert_lote_ancha_kl` | `E_pert_lote_ancha` + paso adaptado |

**Qué no cambia.** El examen, la referencia y el criterio. Las cuatro variantes originales se dejan terminar y se examinan igual; si acaban atascadas, se informa así. `E_pert_lote` no necesita enmienda: su KL ya está en torno a 0,01.

**Por qué no es ajustar al examen.** La decisión sale de los registros de entrenamiento (currículo, KL y dispersión), cuando ninguna variante se había examinado todavía.

### Búsqueda de ajustes de PPO (25 nov; se elige con la validación, nunca con el examen)

**Por qué.** Los registros apuntan a que ninguna variante cumplirá el criterio, pero por un motivo que no responde a la pregunta: los ajustes de PPO se hicieron para el entrenamiento sin normalizar. Las variantes con el paso adaptado a una KL de 0,01 son estables pero lentas (currículo al 30 % tras 7 de 10 millones de pasos), y la de 4 veces más datos va sana pero despacio. Antes de cerrar la parte A hay que buscar unos ajustes razonables.

**Vara de medir: la validación de la referencia.** Cada entrenamiento se valida cada 320.000 pasos en 200 escenarios de la biblioteca de entrenamiento apartados de él, siempre los mismos. `E_pert_val` llega ahí al **72–75,5 %** en 9 de sus 10 repeticiones (73,8 % de media en las repeticiones 0–2; la décima no aprendió) y supera el 50 % entre los 2,6 y los 5,1 millones de pasos. Esa regularidad contrasta con el examen (20–71 %): lo que varía entre repeticiones es cuánto generalizan, no cuánto aprenden.

**Tres sospechas que la búsqueda separa:**

- *El escalado de las entradas.* Llevar las posiciones a [−1, 1] con sus límites (de −10 a 20 m) deja la tolerancia de llegada (0,30 m) en 0,02 unidades: la red necesita mucha más precisión que con metros.
- *La exploración.* Sin normalizar, la dispersión de las órdenes apenas se movía (0,33 → 0,21). Normalizando, baja a 0,01.
- *El tamaño del paso.* La referencia cambiaba la política una KL de 0,02–0,10 por actualización; 0,01 es demasiado prudente.

**Siete configuraciones,** todas con la recompensa normalizada, 3 repeticiones cada una (0, 1 y 2), mismo presupuesto que `E_pert_val`:

| `E_busq_k` | Entradas | Suelo de exploración (`std_min`) | Paso de aprendizaje |
|---|---|---|---|
| 1 | escaladas | no | adaptado a KL 0,03 |
| 2 | escaladas | 0,2 | fijo (3·10⁻⁴) |
| 3 | escaladas | 0,2 | adaptado a KL 0,03 |
| 4 | sin escalar | no | adaptado a KL 0,03 |
| 5 | sin escalar | 0,2 | fijo |
| 6 | sin escalar | 0,2 | adaptado a KL 0,03 |
| 7 | sin escalar | no | fijo (solo la recompensa normalizada) |

El suelo de 0,2 es donde acaba la dispersión de la referencia; 0,03 está dentro de lo que la referencia se movía por actualización.

**Regla de elección, fijada antes de lanzar** (`elegir.py`):

- gana la configuración con mayor media, en sus 3 repeticiones, del mejor éxito de validación;
- si dos quedan a menos de 1 punto, la que antes supera el 50 % de validación;
- **solo pasa a la confirmación** si queda como mucho 2 puntos por debajo de la referencia en esas mismas repeticiones (es decir, 71,8 % o más).

**Confirmación.** La ganadora se entrena de nuevo con 10 repeticiones (`E_pert_gan`) y también con 4 veces más datos (`E_pert_gan_lote`), y las dos pasan el examen con el criterio de la parte A, sin tocar nada.

**Si ninguna pasa:** se informa que, dentro de esta búsqueda, normalizar no iguala al entrenamiento de siempre, y la parte A se cierra con resultado negativo.

**Resultado de la búsqueda (25 nov, noche; `elegir.py`).** Éxito en los 200 escenarios de validación, mejor valor de cada repetición:

| Configuración | Mejor validación (media) | Por repetición | Supera el 50 % a los (M de pasos) | Currículo terminado |
|---|---|---|---|---|
| Referencia (`E_pert_val`, sin normalizar) | 73,8 % | 74,0 / 73,0 / 74,5 | 2,9 / 3,2 / 2,6 | – |
| 1: escaladas, KL 0,03 | 0,0 % | 0 / 0 / 0 | nunca | 0 de 3 |
| 2: escaladas, suelo 0,2 | 0,0 % | 0 / 0 / 0 | nunca | 0 de 3 |
| 3: escaladas, suelo 0,2 y KL 0,03 | 0,0 % | 0 / 0 / 0 | nunca | 0 de 3 |
| 4: sin escalar, KL 0,03 | 20,5 % | 3,5 / 3,0 / 55,0 | – / – / 8,6 | 1 de 3 |
| 5: sin escalar, suelo 0,2 | 66,2 % | 60,0 / 69,5 / 69,0 | 8,3 / 2,2 / 1,6 | 3 de 3 |
| **6: sin escalar, suelo 0,2 y KL 0,03** | **74,0 %** | 73,5 / 74,0 / 74,5 | 1,9 / 1,9 / 1,9 | 3 de 3 |
| 7: sin escalar, solo recompensa normalizada | 17,0 % | 39,0 / 1,5 / 10,5 | nunca | 0 de 3 |

- **Gana la configuración 6** y pasa a la confirmación (hacía falta 71,8 %). Iguala a la referencia en validación (74,0 % frente a 73,8 %) y aprende antes y más parejo: supera el 50 % a los 1,9 millones de pasos en las tres repeticiones (la referencia, entre 2,6 y 3,2).
- **Normalizar solo la recompensa rompe el entrenamiento** (configuración 7, 17 %). Hacen falta las dos correcciones a la vez: el suelo de exploración solo se queda en 66 % y el paso adaptado solo en 20 %.
- **Con las entradas escaladas no aprende ninguna** (0 % en las 9 repeticiones), ni con suelo ni con paso adaptado.
- **Por qué falla el escalado** (medido en local, 30.000 pasos del entorno): los límites declarados son mucho más anchos que lo que la maniobra recorre. Dividir por ellos encoge las posiciones 15 veces (x, y) y 20 veces (distancia al destino), y a la vez dobla los 7 parámetros conocidos. La red ve las posiciones 30–40 veces más pequeñas respecto al resto, en una tarea que pide 0,30 m de precisión. El fallo es del diseño de la variante (escalar por límites), no de normalizar las entradas en general: queda sin probar la normalización con la media y la dispersión medidas.
- **Lanzada la confirmación** (CESGA, 10 repeticiones cada una): `E_pert_gan` (trabajo 12032517) y `E_pert_gan_lote` (12032519), con sus exámenes encadenados. `E_pert_gan_lote` es además la primera prueba limpia de "4 veces más datos", porque `E_pert_lote` llevaba las entradas escaladas.

### Resultado de la confirmación de la ganadora (25 nov, noche; `analizar.py`)

`E_pert_gan` (configuración 6, 10 repeticiones) en `eval_set_v2`, maniobras posibles completadas:

| Perturbaciones | `E_pert_val` (referencia) | `E_pert_gan` | Diferencia (p de Welch) |
|---|---|---|---|
| Ninguna | 56,9 ± 14,3 % (21–73 %) | 59,0 ± 7,3 % (46–71 %) | +2,1 (0,69) |
| **Medias (criterio)** | 56,7 ± 14,2 % (20–71 %) | **60,5 ± 5,7 %** (51–70 %) | +3,8 (0,45) |
| Máximas | 53,3 ± 13,8 % (17–67 %) | 56,7 ± 6,3 % (45–65 %) | +3,4 (0,50) |

- **"Sube el techo": no.** +3,8 puntos, sin significación (hacían falta 5 con p < 0,05).
- **"Es más fiable": sí, según el criterio fijado.** Dispersión 5,7 frente a 14,2 (menos de la mitad) y peor repetición 51 % (mínimo 40 %). Las 10 repeticiones terminan el currículo.
- **Cautela sobre ese "sí":** toda la diferencia viene de la repetición de la referencia que no aprendió (20 %). Sin ella, la referencia es 60,8 ± 6,3 % y `E_pert_gan` queda a −0,3 puntos (p = 0,92). Con 10 repeticiones, 0 fallidas frente a 1 no es una diferencia demostrada.
- **Por familias es la misma política:** dentro de rango 74,7 ± 2,8 % (referencia sin la 9: 73,9 ± 2,7), dinámica fuera de rango 63,9 ± 4,1 (64,3 ± 2,7), geometría fuera de rango 58,8 ± 11,3 (59,9 ± 13,7), las dos fuera 47,8 ± 9,2 (48,9 ± 13,4). La lotería de la geometría no vista sigue igual (de 43 % a 81 % según la repetición).
- **Choca algo menos** (38,2 % frente a 41,8 %) y mueve el volante más bruscamente (2,04 frente a 1,32 °/paso).
- **Con los mismos datos, la configuración 6 no sube el techo de una política sola.** Aporta no dejar repeticiones sin aprender y aprender antes (50 % de validación a los 1,9 millones de pasos en lugar de 2,6–3,2). Con 4 veces más datos sí lo sube: apartado siguiente.

### Resultado de la confirmación con 4 veces más datos (26 nov, madrugada; `analizar.py`)

`E_pert_gan_lote`: la configuración 6 con 32 simuladores, lotes de 1 024 y 40 millones de pasos (el mismo número de actualizaciones). 10 repeticiones en `eval_set_v2`, maniobras posibles completadas:

| Perturbaciones | `E_pert_val` (referencia) | `E_pert_gan` | `E_pert_gan_lote` | Frente a la referencia (p) | Frente a `E_pert_gan` (p) |
|---|---|---|---|---|---|
| Ninguna | 56,9 ± 14,3 % | 59,0 ± 7,3 % | 69,1 ± 5,3 % (62–79 %) | +12,2 (0,027) | +10,1 (0,003) |
| **Medias (criterio)** | 56,7 ± 14,2 % | 60,5 ± 5,7 % | **70,3 ± 4,4 %** (65–80 %) | **+13,6 (0,015)** | +9,8 (< 0,001) |
| Máximas | 53,3 ± 13,8 % | 56,7 ± 6,3 % | 64,8 ± 4,2 % (59–72 %) | +11,5 (0,029) | +8,1 (0,004) |

- **"Sube el techo": sí.** +13,6 puntos con p = 0,015 (hacían falta 5 con p < 0,05). Media intercuartílica 69,3 % [67,6, 72,9] frente a 58,7 % [50,3, 64,5].
- **"Es más fiable": sí.** Dispersión 4,4 frente a 14,2 y peor repetición 65 %. Las 10 repeticiones terminan el currículo.
- **No depende de la repetición fallida de la referencia:** sin ella, +9,5 puntos (p = 0,002). Frente a `E_pert_gan`, que es la misma receta y solo cambia la cantidad de datos, +9,8 (p = 0,0005).
- **Comparaciones múltiples:** contra la referencia se han examinado 9 variantes. El p = 0,015 no pasaría una corrección de Bonferroni (0,05 / 9 = 0,0056); la comparación con `E_pert_gan` (p = 0,0005) y la de sin la repetición fallida (p = 0,002) sí.
- **Choca menos:** 26,7 % de los escenarios frente a 41,8 % (p = 0,009) y 38,2 % de `E_pert_gan`. Se queda sin tiempo algo más (9,7 % frente a 7,1 %).
- **Mejora en todas las familias** (`base`, media ± desviación entre repeticiones):

  | Familia | `E_pert_val` | `E_pert_gan` | `E_pert_gan_lote` | Frente a la referencia (p) |
  |---|---|---|---|---|
  | Dentro de rango (`id`) | 68,6 ± 16,9 % | 74,7 ± 2,8 % | **86,1 ± 3,2 %** | +17,5 (0,010) |
  | Dinámica fuera de rango | 59,5 ± 15,6 % | 63,9 ± 4,1 % | 72,5 ± 6,5 % | +13,1 (0,031) |
  | Geometría fuera de rango | 55,4 ± 19,2 % | 58,8 ± 11,3 % | 68,8 ± 8,9 % (55–82 %) | +13,4 (0,067) |
  | Las dos fuera | 44,8 ± 18,2 % | 47,8 ± 9,2 % | 56,1 ± 7,4 % | +11,3 (0,093) |
  | Al límite | 40,4 ± 6,0 % | 42,8 ± 7,1 % | 54,2 ± 10,2 % | +13,8 (0,002) |

  La dispersión con geometría no vista baja, pero sigue siendo la mayor (55–82 % según la repetición).
- **Por tramos de la maniobra de referencia** (`E_pert_gan` → `E_pert_gan_lote`): 1 tramo, 63,1 → 72,0 %; 2 tramos, 4,4 → 24,4 %; 3 tramos, 71,3 → 81,3 %; 4 tramos, 49,2 → 55,4 %; 5 tramos, 10,8 → 27,2 %.
- **La validación deja de saturarse en el 74 %:** 85,2 ± 4,7 % (79,5–92,5 %), frente a 74,4 ± 2,9 % de `E_pert_gan`. Correlación entre validación y examen: 0,65.
- **Mueve el volante más bruscamente:** 3,18 °/paso frente a 1,32 de la referencia y 2,04 de `E_pert_gan`. Ya subía con la receta nueva y con más datos sube más; no se ha buscado la causa.
- **Coste:** 2,0 h de media con 33 núcleos (1,3–3,1 h según el nodo), unas 65 horas de núcleo por repetición; `E_pert_gan`, 0,9 h con 9 núcleos, unas 8.
- **Qué no separa este resultado:** con 4 veces más simuladores y lotes 4 veces mayores cambia a la vez cuántos datos entran en cada actualización y cuántos se ven en total. No se ha entrenado el control de 40 millones de pasos con 8 simuladores (4 veces más actualizaciones), ni la referencia sin normalizar con 4 veces más datos.
- **Qué se adopta:** según la regla ("la variante más barata que cumpla *sube el techo*"), `E_pert_gan_lote` es la receta de entrenamiento de las vías siguientes.
- **Respuesta a la pregunta de la parte A:** parte del techo de una política sola venía de cómo se entrenaba. Con la recompensa normalizada, la exploración sostenida, el paso adaptado y 4 veces más datos pasa del 56,7 % al 70,3 %. Los ajustes sin más datos no bastan (+3,8), y más datos con las entradas escaladas tampoco (`E_pert_lote`, 35 %).
- **En contexto:** el planificador completa el 93,5 % y choca en el 0,2 %; el destilado, el 73,0 % y choca en el 3,2 %. Una política sola con la receta nueva completa el 70,3 %, pero choca en el 26,7 %.
- **Lo que queda abierto** (sin lanzar):
  - Si aún más datos siguen subiendo. La regla de "Qué viene después" pedía que más datos mejorara, y se cumple en su versión limpia (`E_pert_gan_lote` frente a `E_pert_gan`): está justificado el entorno de entrenamiento por lotes sobre `SimLote`.
  - Si políticas mejores mejoran al planificador. Las de `E_pert_gan_lote` llevan la red y las entradas de siempre, así que `Actores` (experimento 10) las puede cargar sin cambios. No está probado.

### Resultado de las variantes originales y de la enmienda (25 nov, noche; `analizar.py`)

Maniobras posibles completadas en `eval_set_v2` con perturbaciones medias, 10 repeticiones:

| Condición | Completadas (media ± desv.) | Mín.–máx. | Frente a la referencia (p) | Choques | Currículo terminado | Sube el techo | Más fiable |
|---|---|---|---|---|---|---|---|
| `E_pert_val` (referencia) | 56,7 ± 14,2 % | 20–71 % | – | 41,8 % | – | – | – |
| `E_pert_norm` | 0,0 ± 0,1 % | 0–0 % | −56,7 (< 0,001) | 93,7 % | 0 de 10 | no | no |
| `E_pert_norm_kl` | 0,1 ± 0,2 % | 0–0 % | −56,6 (< 0,001) | 94,5 % | 0 de 10 | no | no |
| `E_pert_norm_ln` | 0,4 ± 0,5 % | 0–2 % | −56,3 (< 0,001) | 82,6 % | 0 de 10 | no | no |
| `E_pert_norm_ln_kl` | 0,1 ± 0,2 % | 0–1 % | −56,6 (< 0,001) | 94,8 % | 0 de 10 | no | no |
| `E_pert_lote` | 35,3 ± 10,0 % | 18–50 % | −21,4 (0,001) | 62,8 % | 6 de 10 | no | no |
| `E_pert_lote_ancha` | 0,2 ± 0,3 % | 0–1 % | −56,5 (< 0,001) | 95,5 % | 0 de 10 | no | no |
| `E_pert_lote_ancha_kl` | 45,1 ± 2,6 % | 41–48 % | −11,6 (0,030) | 48,0 % | 10 de 10 | no | sí (ver abajo) |

- **Ninguna de las siete sube el techo.** Todas llevan las entradas escaladas por sus límites, que es lo que la búsqueda ha señalado como causa.
- **Por eso estas variantes no responden a la pregunta** de si LayerNorm o más datos ayudan: lo que miden es el daño del escalado. `E_pert_lote` lo compensa en parte con 4 veces más datos (35 %), pero sigue 21 puntos por debajo.
- **`E_pert_lote_ancha` no aprende** (0,2 %; validación 0,7 %): ninguna repetición pasa del 50–65 % del currículo, ni con la prórroga hasta 60 millones de pasos.
- **`E_pert_lote_ancha_kl` cumple "es más fiable" al pie de la letra, pero rinde peor.** Dispersión 2,6 frente a 14,2 y peor repetición 41 %, con 11,6 puntos menos de media (p = 0,030). La regla de "más fiable" no exigía no empeorar; fue un descuido al escribirla. No se adopta: `E_pert_gan` también la cumple, es 4 veces más barata y no pierde.
- **Dónde pierde `E_pert_lote_ancha_kl`: solo en los viñedos no vistos.** Validación 71,2 ± 3,3 % (referencia, ~74 %). En el examen, por familias (`base`, 10 repeticiones):

  | Familia | `E_pert_val` | `E_pert_gan` | `E_pert_lote_ancha_kl` |
  |---|---|---|---|
  | Dentro de rango (`id`) | 68,6 ± 16,9 % | 74,7 ± 2,8 % | 73,4 ± 3,6 % |
  | Dinámica fuera de rango | 59,5 ± 15,6 % | 63,9 ± 4,1 % | 60,2 ± 4,6 % |
  | Geometría fuera de rango | 55,4 ± 19,2 % | 58,8 ± 11,3 % | **26,1 ± 2,9 %** |
  | Las dos fuera | 44,8 ± 18,2 % | 47,8 ± 9,2 % | **18,7 ± 3,1 %** |
  | Al límite | 40,4 ± 6,0 % | 42,8 ± 7,1 % | 34,2 ± 5,4 % |

  Aprende lo entrenado igual que las demás, y con geometría no vista las 10 repeticiones se quedan en el 22–30 % (−29 puntos, p < 0,001). Cambia tres cosas a la vez (entradas escaladas, LayerNorm y red ancha), así que no se puede decir cuál lo causa.
- Sin perturbaciones y con las máximas el cuadro es el mismo (tabla completa con `analizar.py`).

### Referencia ya medida (25 nov, en local)

`E_pert_val` en `eval_set_v2`, 10 repeticiones: **56,7 ± 14,2 %** con perturbaciones medias (de 20 % a 71 % según la repetición; media intercuartílica 58,7 %), 56,9 ± 14,3 % sin perturbaciones y 53,3 ± 13,8 % con las máximas. Choca en el 42–44 % de los escenarios. Una de las 10 repeticiones no aprendió la maniobra (20 %).

Con esa dispersión, "sube el techo" exige en la práctica unos 10 puntos de mejora, salvo que la variante sea también mucho más regular.

**De dónde sale la dispersión (25 nov, noche; solo la referencia, ya examinada).** Maniobras posibles completadas por familia de escenarios del examen, repetición a repetición (perturbaciones medias):

| Repetición | Validación | Dentro de rango (118) | Dinámica fuera de rango (114) | Geometría fuera de rango (120) | Las dos fuera (119) | Caso límite (50) | Total (541) |
|---|---|---|---|---|---|---|---|
| 0 | 74,0 | 70,3 | 59,6 | 50,0 | 37,0 | 34,0 | 53,4 |
| 1 | 73,0 | 76,3 | 64,0 | 52,5 | 47,1 | 46,0 | 60,1 |
| 2 | 74,5 | 73,7 | 64,9 | **81,7** | **73,9** | 40,0 | 70,4 |
| 3 | 74,0 | 70,3 | 65,8 | 50,8 | 39,5 | 30,0 | 54,9 |
| 4 | 72,5 | 75,4 | 62,3 | **84,2** | **69,7** | 42,0 | 70,6 |
| 5 | 75,5 | 78,0 | 69,3 | 57,5 | 44,5 | 48,0 | 62,3 |
| 6 | 73,0 | 75,4 | 62,3 | 59,2 | 42,0 | 42,0 | 59,5 |
| 7 | 75,5 | 74,6 | 65,8 | 57,5 | 44,5 | 48,0 | 60,8 |
| 8 | 72,0 | 71,2 | 64,9 | 45,8 | 42,0 | 36,0 | 54,7 |
| 9 (no aprendió) | 19,5 | 21,2 | 15,8 | 15,0 | 7,6 | 38,0 | 20,1 |
| **Media ± desv. sin la 9** | | 73,9 ± 2,7 | 64,3 ± 2,7 | 59,9 ± 13,7 | 48,9 ± 13,4 | 40,7 ± 6,3 | 60,8 ± 6,3 |

- **Dentro de rango y con dinámica fuera de rango, todas las repeticiones rinden igual** (± 2,7 puntos). Dentro de rango coincide con la validación (74 %).
- **La dispersión está en la geometría fuera de rango:** dos repeticiones (2 y 4) completan el 82–84 %; las otras siete, el 46–59 %. Lo mismo cuando además cambia la dinámica (70–74 % frente a 37–47 %).
- **La validación no lo ve:** sin la repetición 9, su correlación con el examen es 0,1. Sirve para saber si el entrenamiento ha funcionado, no para elegir la política que mejor generaliza.
- **Consecuencia para la búsqueda:** elegir ajustes con esta validación solo puede encontrar recetas que aprendan igual o antes, no que generalicen mejor. Hace falta un **conjunto de desarrollo** con la distribución del examen y escenarios distintos.
- **Generado:** `data/eval/dev_set_v2.json`, como el examen (`scripts/build_eval_set.py --n 120 --n-edge 100 --n-nominal 20 --mirror-frac 0.5`) con otra semilla (2028 en vez de 2027). 600 escenarios, 537 posibles (el examen, 541) y ninguno repetido con el examen. Todavía no se usa para nada: cómo usarlo (elegir `best_model`, elegir ajustes) se fijará antes de mirar un solo resultado con él.
- Las maniobras de 5 tramos no las completa casi ninguna repetición (10 ± 4 % de 36).
- La tabla no muestra los 20 escenarios nominales (70–100 % según la repetición).

## Parte B · Imaginar sin políticas aprendidas

**Pregunta.** ¿Cuánto del 94–97 % se debe a las políticas aprendidas y cuánto a imaginar con el vehículo identificado?

**Qué se construye** (`sin_politicas.py`, modelo `sinpol` del examen). El planificador del experimento 10 con una reserva **clásica** en lugar de redes. Ninguna red aprendida.

- **Lo que comparte con el mejor modelo:** el filtro de partículas, imaginar cada candidata hasta el final con el vehículo más probable y 4 muestras del filtro, la misma nota (éxito > sin terminar > choque), la opción de parar, decidir cada 0,5 s, el modo perezoso y la corrección aprendida mientras conduce.
- **Las candidatas:** el seguidor de `experiments/07_benchmark/clasico.py` sobre planes de Hybrid A* calculados desde donde está el vehículo y con el vehículo que identifica el filtro: tres con holgura mínima de 0, 0,10 y 0,20 m (hasta 5 tramos) y uno solo hacia delante (giro en bombilla).
- **Replanificar hace de "retroceder y reintentar":** cuando lo mejor es parar y el vehículo ya está parado, vuelve a planificar desde ahí. Hybrid A* decide si hay que retroceder.
- **Dos números fijados de antemano, sin ajustar:** como mucho 6 replanificaciones por episodio y 2 s entre dos. Las ganancias del seguidor son las del 5 de noviembre (biblioteca de entrenamiento).
- **Ajuste respecto a la primera redacción de este README** (antes de examinar nada): eran planes con 1, 3 y 5 tramos por cada holgura (9 planes). Se dejaron en 4 porque cada plan de Hybrid A* tarda decenas de segundos.

**Criterio (fijado el 25 nov 2026).** En `eval_set_v2`, condiciones `base` y `ambas`, frente a la octava ronda:

- queda a **3 puntos o menos** en las dos: las políticas aprendidas no son necesarias para el resultado. Lo que aporta el trabajo es imaginar e identificar;
- queda a **10 puntos o más** en alguna: la reserva aprendida está justificada;
- entre medias: aportan, pero menos de lo que parecía.

Se informa además del tiempo por decisión y, aparte, del de Hybrid A*.

**Estado (25 nov):** escrito y probado (`tests/test_sin_politicas.py`: el seguidor da la misma orden que la clásica paso a paso, y el planificador completa un escenario). El examen se pasó en el clúster (`cluster/tareas/cimientos_sinpol.txt`); resultado en el apartado siguiente.

**Comprobación local antes de lanzar** (40 escenarios de `eval_set_v2`, uno de cada 15, perturbaciones medias; no es el examen):

| | Completadas (39 posibles) | Choques (40) | Sin tiempo |
|---|---|---|---|
| Planificador sin políticas | 29 | 0 | 11 |
| Octava ronda | 34 | 0 | 6 |
| Clásica (vehículo medio) | 19 | 13 | 8 |

- Se comporta como se esperaba: hereda el "no chocar" de imaginar con el vehículo identificado. Sus 10 fallos son quedarse parado tras agotar las replanificaciones, casi todos en los casos límite.
- **Es muy caro:** Hybrid A* gasta una mediana de 157 s por episodio (media de 700 s, con un episodio de 104 minutos) en el portátil cargado. El examen completo solo cabe en el clúster.
- La clásica da exactamente los mismos 40 episodios antes y después de separar su seguidor en `orden_seguidor`.
- Lanzadas en el clúster las condiciones `base` y `ambas` (las del criterio) y `nivel0` y `nivel1`. `sensores`, `reservada` y las de GPS no se lanzan por coste, salvo que hagan falta.

### Resultado del examen (25 nov, noche; `analizar_sinpol.py`)

`eval_set_v2`, 600 escenarios (541 posibles), los mismos para los tres. Maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Condición | Clásica (vehículo medio) | Sin políticas | Octava ronda | Sin políticas frente a la octava | Solo acierta la octava / solo sin políticas |
|---|---|---|---|---|---|
| Sin perturbaciones (`nivel0`) | 50,6 % (44,8 %) | 73,9 % (0,2 %) | 96,9 % (0,0 %) | −22,9 | 125 / 1 |
| Perturbaciones medias (`base`) | 43,4 % (46,7 %) | **62,5 %** (0,0 %) | 93,5 % (0,2 %) | **−31,1** | 171 / 3 |
| Perturbaciones máximas (`nivel1`) | 35,1 % (48,5 %) | 50,3 % (0,0 %) | 89,6 % (0,0 %) | −39,4 | 214 / 1 |
| Ruido y dinámica desconocida (`ambas`) | 42,0 % (48,5 %) | **52,1 %** (1,7 %) | 91,3 % (1,2 %) | **−39,2** | 213 / 1 |

Todas las diferencias con la octava tienen p < 10⁻³⁵ (McNemar exacto).

**Criterio: la reserva aprendida está justificada.** Sin políticas queda a 31,1 puntos en `base` y a 39,2 en `ambas`; el umbral eran 10.

**Qué aporta cada pieza** (perturbaciones medias; reparto aproximado, porque el planificador sin políticas también replanifica):

- **Imaginar con el vehículo identificado y poder parar:** de 43,4 % a 62,5 % (+19 puntos) y, sobre todo, de chocar en el 46,7 % de los escenarios a no chocar en ninguno. Sin una sola red.
- **Las políticas aprendidas como candidatas:** de 62,5 % a 93,5 % (+31 puntos).

**Cómo falla sin políticas** (`base`, 203 fallos):

- **Todos son quedarse sin tiempo, ninguno un choque.** En 160 agotó las 6 replanificaciones; pasa parado el 70 % del episodio y acaba a una mediana de 3,0 m del destino.
- **Falla en las maniobras con marcha atrás:**

  | Tramos de la maniobra de referencia | Escenarios | Sin políticas | Octava ronda |
  |---|---|---|---|
  | 1 (solo hacia delante) | 303 | 82,8 % | 98,3 % |
  | 2 | 9 | 33,3 % | 88,9 % |
  | 3 | 167 | 49,7 % | 92,8 % |
  | 4 | 26 | 3,8 % | 76,9 % |
  | 5 | 36 | 0,0 % | 69,4 % |

- **Por familias:** 71,2 % dentro de rango (94,1 % la octava), 81,7 % con geometría fuera de rango (99,2 %), 51,8 % con dinámica fuera de rango (92,1 %) y 10,0 % en los casos límite (76,0 %).
- **Lectura:** al imaginar el seguidor sobre un camino de Hybrid A* con el vehículo real (retardos, cambio de marcha de 1 s), casi ningún camino con varias maniobras llega sin rozar, y el planificador prefiere parar. Las políticas aprendidas sí saben maniobrar con esos retardos.

**Coste.** 4,4 s de media por decisión (contando Hybrid A*, 393 s por episodio) y 2,9 replanificaciones por episodio, en un núcleo del CESGA. La octava decide en 210–300 ms. No cabe en los 500 ms disponibles.

**Alcance del veredicto.** Vale para esta reserva clásica: el seguidor del experimento 07 sobre 4 caminos de Hybrid A*, con 6 replanificaciones. No demuestra que ninguna reserva clásica pueda acercarse: un seguidor que anticipe los retardos o un MPPI clásico alrededor del camino podrían recortar la diferencia en las maniobras de varios tramos. No se ha probado.

## Parte C · Un examen que no hayamos escrito nosotros

- **C1 (barato):** sensores con errores como los de un GPS real, además del ruido de siempre (`GpsError` en `src/headland_rl/envs/reservada.py`, `--gps-level` en el examen). Nivel 1, provisional y sin medidas del Twizy:
  - un error de posición de 3 cm que dura unos 20 s en vez de cambiar en cada paso;
  - un salto de unos 10 cm durante 3 s, una vez por minuto de media;
  - la posición y el rumbo llegan con 0,1 s de retraso.

  Ni el filtro ni el simulador interno saben nada de esto. Condiciones nuevas del examen: `gps` (con el ruido de sensores), `gps_ambas` (además, dinámica desconocida) y `gps2` (el doble).

  **Criterio (fijado el 25 nov 2026):** el resultado "se sostiene" si el mejor modelo (octava ronda) pierde menos de 5 puntos en `gps` frente a `sensores` y en `gps_ambas` frente a `ambas`, y choca en menos del 2 % de los escenarios.
- **C2:** benchmarks públicos de aparcamiento (Tactics2D/DLP de HOPE, ParkBench). Necesitan que la política reciba el objetivo y los obstáculos vistos desde el vehículo: va con la vía 5.
- **C3:** registros reales, cuando se retome el Twizy (experimentos 05 y 06).

**Resultado de C1 (25 nov; `analizar_gps.py`).** Maniobras posibles completadas y, entre paréntesis, escenarios con choque; cada condición se compara escenario a escenario con su referencia (McNemar):

| Modelo | `sensores` | `gps` | `gps2` | `ambas` | `gps_ambas` |
|---|---|---|---|---|---|
| Octava ronda | 92,4 % (1,0 %) | 90,8 % (2,8 %); pierde 16, gana 7, p = 0,09 | 82,8 % (7,8 %); 59 / 7 | 91,3 % (1,2 %) | 86,3 % (5,2 %); 34 / 7, p = 2,5·10⁻⁵ |
| F_pert (repetición 0) | 69,9 % (33,0 %) | 64,9 % (37,3 %); 39 / 12 | 59,7 % (42,0 %) | 66,9 % (34,8 %) | 62,5 % (39,3 %); 36 / 12 |
| Clásica | 43,3 % (46,7 %) | 42,3 % (47,7 %); 64 / 59 | 37,5 % (50,0 %) | 42,0 % (48,5 %) | 36,6 % (52,3 %); 85 / 56 |

- **Criterio: no se cumple.** En `gps` pierde 1,7 puntos pero choca en el 2,8 % (límite, 2 %); en `gps_ambas` pierde 5,0 puntos y choca en el 5,2 %.
- De los 17 choques de `gps`, 11 son contra una fila, 4 por el lateral y 2 por arriba. Lo que más pierde son los vehículos fuera de rango (9 de los 16 escenarios perdidos).
- El tiempo por decisión no cambia (unos 295 ms).
- Falta el planificador sin políticas con GPS (parte B). C2 y C3, sin empezar.

## Uso

```bash
# una repetición en local (prueba corta)
uv run python scripts/train.py --config configs/train_E_pert_norm.yaml --seed 0 --timesteps 200000
# en el CESGA, todo de una vez (entrenamientos, sus exámenes al terminar, parte B y parte C1):
#   ssh ft3 'cd $STORE/HeadlandRL && bash experiments/14_cimientos/lanzar.sh'      (A, E = enmienda, B, C)
# o por partes, a mano. Las cuatro variantes originales, 10 repeticiones cada una:
for C in E_pert_norm E_pert_norm_ln; do sbatch --array=0-9 --export=ALL,COND=$C,NO_EXAM=1 cluster/train.sbatch; done
for C in E_pert_lote E_pert_lote_ancha; do sbatch --array=0-9 --cpus-per-task=33 --mem=24G --export=ALL,COND=$C,NO_EXAM=1,N_ENVS=32 cluster/train.sbatch; done
# examen de las repeticiones entrenadas (salta lo ya hecho)
sbatch --array=0-6 --export=ALL,TAREAS=cluster/tareas/cimientos_examen.txt cluster/lote.sbatch
# tabla y criterio
uv run python experiments/14_cimientos/analizar.py
# búsqueda de ajustes: 7 configuraciones x 3 repeticiones, y elegir con la validación
for K in 1 2 3 4 5 6 7; do sbatch --job-name=E_busq_$K --array=0-2 --export=ALL,COND=E_busq_$K,NO_EXAM=1 cluster/train.sbatch; done
uv run python experiments/14_cimientos/elegir.py
# parte B: el planificador sin políticas en las 6 condiciones del examen nuevo (base y ambas, las del criterio)
sbatch --array=0-5 --export=ALL,TAREAS=cluster/tareas/cimientos_sinpol.txt cluster/lote.sbatch
uv run python experiments/11_robustez/analizar.py   # tabla; la octava ronda está en runs/robustez/octava
```
