# Experimentos de investigación (self-supervised, JEPA y modelos del mundo)

Cada carpeta es una línea de trabajo con su propio README, sus scripts y, si hace falta, sus configuraciones. Todos reutilizan el entorno (`src/headland_rl`), el alumno del paso F (`src/headland_rl/adaptation.py`) y el conjunto de examen (`data/eval/eval_set_v1.json`). Las utilidades comunes están en [comun.py](comun.py).

> **Estado:** código generado sin ejecutar ni probar. Antes de usarlo en el CESGA hay que pasar una prueba corta de cada script.

| Carpeta | Idea | Depende de |
|---|---|---|
| [01_adaptacion_sin_etiquetas](01_adaptacion_sin_etiquetas/) | Dinámica no modelada (pendiente, deslizamiento, holgura...) y reajuste del codificador JEPA **sin etiquetas** | F, F-JEPA |
| [02_monitor_seguridad](02_monitor_seguridad/) | Error de predicción latente como alarma de "dinámica desconocida" y acción de abortar | F-JEPA |
| [03_identificacion_activa](03_identificacion_activa/) | Sondas de identificabilidad y recompensa por "sondear" el vehículo | F |
| [04_modelo_mundo_latente](04_modelo_mundo_latente/) | Modelo del mundo latente: escudo de seguridad y planificación MPPI | E o F |
| [05_preentrenamiento_real](05_preentrenamiento_real/) | Preentrenar el codificador con registros reales del Twizy | registros del CAR |
| [06_real_a_sim](06_real_a_sim/) | Ajustar el simulador (y los rangos de aleatorización) a registros reales | registros del CAR |
| [07_benchmark](07_benchmark/) | Benchmark público HeadlandTurn: protocolo, líneas base y clasificación | todo lo anterior |

La dinámica no modelada está en `src/headland_rl/envs/unmodeled.py`. Se activa con `unmodeled_level` en la configuración, o por episodio con `reset(options={"unmodeled": UnmodeledDynamics(...)})`. Con nivel 0, el simulador es exactamente el de siempre.
