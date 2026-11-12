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

La dinámica no modelada está en `src/headland_rl/envs/unmodeled.py`. Se activa con `unmodeled_level` en la configuración, o por episodio con `reset(options={"unmodeled": UnmodeledDynamics(...)})`. Con nivel 0, el simulador es exactamente el de siempre.
