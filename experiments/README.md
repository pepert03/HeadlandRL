# Experimentos de investigación (self-supervised, JEPA y modelos del mundo)

Cada carpeta es una línea de trabajo con su propio README, sus scripts y, si hace falta, sus configuraciones. Todos reutilizan el entorno (`src/headland_rl`), el alumno del paso F (`src/headland_rl/adaptation.py`) y el conjunto de examen (`data/eval/eval_set_v1.json`). Las utilidades comunes están en [comun.py](comun.py).

> **Estado (12 nov 2026):** ejecutados con 10 semillas 01, 02 (`sorpresa.py` y `abortar.py`, con F_pert-JEPA), 08 (reajuste v2, identificabilidad e identificación mientras conduce) y la línea base clásica de 07 (`clasico.py`). Resultados en `docs/reporting.md` (8 de noviembre). El 04 se adaptó a E_pert/F_pert y está ejecutado (10–11 nov): el modelo del mundo funciona como alarma de parada, pero no como escudo ni con MPPI. El 09 (híbrido) y el 10 (rollout) están ejecutados; el 10 sube del 58 % al 80 % de maniobras completadas con 10 políticas (11 nov) y al 85 % con 70. Identificando además el vehículo mientras conduce con un filtro de partículas, llega al 89 / 85 / 80,5 % según las perturbaciones, y retrocediendo y volviendo a intentarlo en vez de quedarse parado, al 95 / 92 / 87,5 %, con choques por debajo del 1 % (12 nov). El resto (03, 05, 06 y los demás scripts de 07) es código generado sin ejecutar ni probar: antes de usarlo hay que pasar una prueba corta de cada script.

| Carpeta | Idea | Depende de |
|---|---|---|
| [01_adaptacion_sin_etiquetas](01_adaptacion_sin_etiquetas/) | Dinámica no modelada (pendiente, deslizamiento, holgura...) y reajuste del codificador JEPA **sin etiquetas** | F, F-JEPA |
| [02_monitor_seguridad](02_monitor_seguridad/) | Error de predicción latente como alarma de "dinámica desconocida" y acción de abortar | F-JEPA |
| [03_identificacion_activa](03_identificacion_activa/) | Sondas de identificabilidad y recompensa por "sondear" el vehículo | F |
| [04_modelo_mundo_latente](04_modelo_mundo_latente/) | Modelo del mundo latente: escudo de seguridad, alarma de parada y planificación MPPI | E o F |
| [05_preentrenamiento_real](05_preentrenamiento_real/) | Preentrenar el codificador con registros reales del Twizy | registros del CAR |
| [06_real_a_sim](06_real_a_sim/) | Ajustar el simulador (y los rangos de aleatorización) a registros reales | registros del CAR |
| [07_benchmark](07_benchmark/) | Benchmark público HeadlandTurn: protocolo, líneas base y clasificación | todo lo anterior |
| [08_jepa_cuello_botella](08_jepa_cuello_botella/) | JEPA v2: reajuste sin etiquetas a través de la estimación del vehículo, con el oráculo E_full | E_full, F_pert |
| [09_hibrido](09_hibrido/) | Solución híbrida clásica + aprendida: relevo, selector al empezar y RL residual | E_pert, F_pert, clásica |
| [10_rollout](10_rollout/) | Imaginar antes de actuar: simular cada 0,5 s varias políticas con el mapa y el vehículo estimado, y seguir la mejor | E_pert, F_pert |
| [11_robustez](11_robustez/) | Examen de robustez: giros a izquierdas, ruido de sensores, dinámica que nadie conoce y seguir por la calle, en un examen nuevo de 600 escenarios | 10 |
| [12_destilado](12_destilado/) | Destilar el planificador del 10 en una sola red (DAgger con el planificador de experto) | 10 |
| [13_oblicuo](13_oblicuo/) | Entrenar con el fin de calle oblicuo (parcelas que no son rectangulares) y añadir esas políticas a la reserva del planificador | 10, 11 |
| [14_cimientos](14_cimientos/) | Cimientos de la fase siguiente: entrenar una política con las entradas y la recompensa normalizadas y más datos; el planificador con candidatas clásicas en lugar de políticas aprendidas; errores de GPS que duran | 10, 11 |
| [15_reserva](15_reserva/) | Políticas entrenadas con la receta nueva del 14 en la reserva del planificador, eligiendo la composición con un conjunto de desarrollo y confirmando una vez en el examen | 10, 13, 14 |
| [16_modelo_hibrido](16_modelo_hibrido/) | Vía 1: modelo del mundo híbrido (la física más una red que aprende sin etiquetas lo que la física no explica, con su incertidumbre). Primero, el techo: el planificador con un modelo interno perfecto | 10, 11, 14 |
| [17_largas](17_largas/) | Vía 6: políticas entrenadas solo con maniobras de 4 o 5 tramos (dos de cada tres fallos del mejor modelo), añadidas a la reserva del planificador | 10, 14, 15 |
| [18_seguridad](18_seguridad/) | El modelo aprendido como seguridad ante una dinámica más fuerte: la base aprendida del 16 solo en los actuadores, con y sin efectos de tipo tope en su entrenamiento | 10, 16 |
| [19_posible](19_posible/) | Un modelo aprendido de qué maniobras son posibles, para que el planificador con especialistas solo sea prudente donde la maniobra parece imposible | 10, 17 |
| [20_otra_fisica](20_otra_fisica/) | Fuera del simulador propio: el mismo vehículo en otro motor de física (MuJoCo, cuatro ruedas, agarre y pendiente), sin reentrenar nada | 10, 11, 16 |
| [21_latente](21_latente/) | Un modelo del mundo latente con valor (al estilo TD-MPC2) entrenado en MuJoCo, frente al planificador con el modelo escrito a mano | 04, 10, 20 |
| [22_latente_grande](22_latente_grande/) | El modelo latente del 21 a tamaño completo (capas de 512), entrenado con tarjeta gráfica | 21 |
| [23_latente_calles](23_latente_calles/) | El modelo latente pequeño del 21 entrenado también con saltos de 5 y 6 calles, que era donde fallaba | 21, 22 |
| [24_latente_estimado](24_latente_estimado/) | El modelo latente del 23 recibiendo el vehículo que estima el filtro de la octava ronda, en lugar del real | 10, 23 |
| [25_latente_entrenado_estimado](25_latente_entrenado_estimado/) | El modelo latente entrenado ya con el vehículo estimado, para que aprenda a convivir con ese error | 23, 24 |
| [26_hibrido_latente](26_hibrido_latente/) | Menos choques sin entrenar: margen en el filtro y las políticas latentes como candidatas del planificador de la octava ronda | 10, 25 |
| [27_conjunto_mundo](27_conjunto_mundo/) | Que decida el modelo del mundo: los tres modelos latentes eligen entre sus propuestas imaginando en su propio latente, sin el simulador escrito a mano | 25, 26 |
| [28_latente_imposibles](28_latente_imposibles/) | Los modelos del mundo entrenados viendo también maniobras imposibles (la esquina difícil de los rangos), para que las reconozcan y no choquen | 25, 27 |
| [29_latente_memoria](29_latente_memoria/) | Un modelo del mundo con memoria: identifica el vehículo viendo cómo ha respondido en sus últimas decisiones, sin el filtro de partículas ni el modelo de bicicleta | 25, 27 |
| [30_latente_mapa](30_latente_mapa/) | Un modelo del mundo que ve el viñedo: un mapa local de ocupación en lugar de los 3 números del viñedo, probado también en formas que los números no describen (paredes más cerca, cabecera en cuña) | 13, 23, 29 |
| [31_latente_ruido](31_latente_ruido/) | La memoria del experimento 29, entrenada con ruido de sensores (nivel sorteado en cada episodio): ¿aguanta el ruido sin perder lo que hacía sin él? | 27, 29 |
| [32_latente_sin_guia](32_latente_sin_guia/) | Entrenar el modelo del mundo sin el camino guía de Hybrid A*: premio por acercarse a la meta, salidas conduciendo al azar desde la meta y sin demostraciones, quitando una pieza cada vez | 4, 23, 28 |
| [33_latente_parar](33_latente_parar/) | Que el modelo del experimento 31 sepa parar en las maniobras imposibles: una regla de parar mejor con los mismos modelos (que la nota baja dure, o que los modelos imaginen el choque), elegida con trazas grabadas y sin entrenar nada | 27, 28, 31 |
| [34_latente_fisica_nueva](34_latente_fisica_nueva/) | Una física que el modelo del mundo no ha visto (actuadores con fallos, barro, ladera) como si fuera el vehículo real: cuánto pierde y cuánto recupera reajustándolo con unos minutos de conducción grabada, sin etiquetas del vehículo ni del terreno | 11, 20, 31, 33 |
| [35_regla_fisica_nueva](35_regla_fisica_nueva/) | Recalibrar el aviso de choque de la regla de parar en una física nueva con unos minutos de maniobras grabadas (con o sin saber cómo acabaron), para recuperar en la ladera las maniobras que abandona sin estropear el campo; comprobado también en una física apartada (ladera con actuadores con fallos) | 33, 34 |
| [36_examen_final](36_examen_final/) | Examen final para el paper: los seis sistemas del trabajo (clásico, política sola, octava ronda y tres modelos del mundo) en las once condiciones, una sola vez, en el examen que nadie ha tocado (`eval_set_v12`), con las afirmaciones del paper fijadas antes. **Se cumplen las seis**: el modelo del mundo supera a la octava ronda en MuJoCo (campo y físicas nuevas) y empata con ella en el simulador propio, chocando algo más | 11, 20, 27, 31, 33, 34, 35 |

La dinámica reservada y el ruido de sensores del examen de robustez están en `src/headland_rl/envs/reservada.py` (`--reservada-level` y `--sensor-level` en `scripts/evaluate_regimes.py`).

La dinámica no modelada está en `src/headland_rl/envs/unmodeled.py`. Se activa con `unmodeled_level` en la configuración, o por episodio con `reset(options={"unmodeled": UnmodeledDynamics(...)})`. Con nivel 0, el simulador es exactamente el de siempre.
