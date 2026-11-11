# 04 · Modelo del mundo latente: escudo de seguridad y planificación

**Idea.** Un **modelo del mundo** aprendido que imagina el futuro en un espacio latente. El estado latente sale de la observación actual, la geometría del mapa y el historial de 32 pasos, sin el vehículo real, así que es desplegable. Avanza con las acciones y tiene dos cabezas: **riesgo de choque** y **error respecto al objetivo**. Con él se prueban dos usos:

1. **Escudo** (`escudo.py`): F_pert propone una acción y el modelo imagina 1 s manteniéndola. Si el riesgo predicho supera un umbral, se elige entre alternativas la más segura y parecida a la propuesta.
2. **Planificación MPPI** (`mppi.py`): sin política. Muestrea secuencias de acciones, las simula en el espacio latente y ejecuta la primera de la mejor (estilo PLDM / V-JEPA 2-AC, a escala minúscula).

**Por qué ahora (10 nov 2026).** La alarma JEPA del experimento 02 no prevé choques (AUC 0,53), y la de movimiento real tampoco (0,50). Aquí el riesgo de choque se aprende directamente, condicionado a las acciones.

## Pasos

| # | Script | Qué hace |
|---|---|---|
| 1 | `recoger_datos.py` | E_pert (con la μ real) y F_pert conducen en la biblioteca de entrenamiento, con ruido por episodio (σ ∈ {0; 0,1; 0,2; 0,4}) y dinámica no modelada de nivel 0 a 1. 4 semillas × 1 M pasos. Guarda solo obs base + μ y acción: `datos.py` reconstruye el historial (comprobado: idéntico al del entorno). |
| 2 | `entrenar_modelo.py` | Desenrollado de 10 pasos: pérdida latente con objetivo EMA, choque y objetivo. El paso terminal cuenta (así ve los choques). Valida con el 10 % de los episodios apartados. |
| 3 | `elegir_umbral.py` | Umbral del escudo elegido en la biblioteca de entrenamiento (400 escenarios, nivel 0,5, F_pert semillas 0–2; umbrales 0,3 / 0,5 / 0,7 / 0,9; 1 = sin escudo). |
| 4 | `evaluate_regimes.py` | Examen con `--model escudo:...` (F_pert semillas 0–9, niveles 0 / 0,5 / 1) y `--model mppi:...`. |

Cadena en el clúster: `mundo_datos.sbatch` → `mundo_modelo.sbatch` → `mundo_calibrar.sbatch` → `elegir_umbral.py` → `mundo_examen.sbatch`; y `mundo_mppi.sbatch` tras el modelo.

## Criterios (fijados antes de examinar)

- **Modelo:** prevé choques si el AUC de "choca en el próximo segundo" (10 pasos) con episodios apartados es ≥ 0,75. Comparación: alarma JEPA 0,53 y alarma física 0,50 (experimento 02).
- **Escudo:** mejora si F_pert + escudo supera a F_pert en éxito sobre factibles (Welch, p < 0,05) en algún nivel sin empeorar en ninguno. Un resultado secundario es si reduce los choques.
- **MPPI:** exploratorio. Se compara con F_pert y con la clásica, y se mide el tiempo por paso pensando en el ordenador del Twizy.

## Resultados (10 nov 2026)

- **Modelo:** cumple. Con episodios apartados, el AUC de choque es 0,94 a 1 paso, 0,94 a 0,5 s, **0,94 a 1 s** y 0,98 a 2 s. Error de posición a 1 s: 4,4 cm y 1,8°. Entrenado en 21 min (30 000 iteraciones, 4 hilos; con 32 hilos iba unas 40 veces más lento).
- **Escudo:** no mejora. Calibración en la biblioteca, nivel 0,5, F_pert semillas 0–2:

  | riesgo | h | éxito | choques | pasos intervenidos por episodio |
  |---|---|---|---|---|
  | sin escudo | – | **70,2 %** | 28,6 % | 0 |
  | 0,9 | 10 | 68,1 % | 25,8 % | 14,3 |
  | 0,9 | 5 | 67,2 % | 30,3 % | 7,7 |
  | 0,9 | 3 | 67,7 % | 30,5 % | 5,2 |
  | 0,7 | 10 / 5 / 3 | 60,2 / 61,9 / 62,5 % | 28,4 / 33,4 / 35,0 % | 28,8 / 16,0 / 10,8 |
  | 0,5 | 10 / 5 / 3 | 55,2 / 56,7 / 58,8 % | 29,7 / 36,8 / 37,6 % | 40,4 / 24,8 / 17,1 |
  | 0,3 | 10 | 49,5 % | 32,0 % | 55,7 |

  La regla elige "sin escudo", así que no hay examen. Con h = 10 cambia choques por tiempos agotados. Con h corto, las alternativas (girar al tope o dar marcha atrás) chocan por sí mismas.
- **MPPI** (N = 256, T = 20, examen completo): 0 % de éxito en los tres niveles, con un 98 % de tiempo agotado. Termina a 9,5 m del objetivo tras recorrer 4,2 m (F_pert recorre 14 m). Hace falta un coste a largo plazo.

## Segunda ronda (10 nov, noche)

**Escala del riesgo.** Al entrenar, los choques (0,16 % de los pasos) pesan ~630 veces más (`pos_weight`). Por eso el riesgo del modelo está inflado: la probabilidad real es aproximadamente sigmoid(logit(r) − 6,45). Equivalencias aproximadas:

| r | 0,9 | 0,99 | 0,999 | 0,9999 |
|---|---|---|---|---|
| Probabilidad real | ~1,5 % | ~14 % | ~61 % | ~94 % |

Los umbrales de la primera calibración del escudo (0,3–0,9) eran demasiado bajos: intervenía casi sin peligro.

- **Escudo, repetición:** umbrales 0,99 / 0,999 / 0,9999 con h = 10 y h = 3, con la misma regla de elección (`elegir_umbral.py`, en la biblioteca). Si gana a "sin escudo", se examina (`mundo_examen.sbatch`).
- **Alarma de parada** (`parada.py`): F_pert conduce; si el riesgo imaginado manteniendo la orden supera el umbral durante `paciencia` pasos, el vehículo para y se queda parado (aviso al operador). La señal es el logit, para no saturar en float32.
  - Rejilla en la biblioteca (nivel 0,5, F_pert semillas 0–2): h ∈ {3, 5, 10}, r ∈ {0,99; 0,999; 0,9999}, paciencia ∈ {1, 3}.
  - Regla (`elegir_parada.py`): entre los ajustes con ≤ 5 % de paradas innecesarias (F_pert solo completaba la maniobra y con la alarma no), el que evita más choques.
  - **Criterio:** sirve si reduce los choques de F_pert en los tres niveles del examen (Welch, p < 0,05) con ≤ 5 % de paradas innecesarias de media (`analizar_parada.py`).
  - **AUC como en el experimento 02** (`sorpresa.py --monitor mundo`, h = 10, aviso 1 s antes): para comparar con la alarma JEPA (0,53) y la física (0,50).
- Cadena: `parada_calibrar.sbatch` → `elegir_parada.py` → `parada_examen.sbatch`; `monitor_mundo.sbatch`; `mundo_calibrar.sbatch` (H, RIESGOS) → `elegir_umbral.py` → `mundo_examen.sbatch`.

## Resultados de la segunda ronda (11 nov 2026)

- **Alarma de parada: cumple.**
  - Calibración (biblioteca, nivel 0,5, semillas 0–2; `elegir_parada.py`): con r = 0,9999 no salta nunca; con 0,999 evita como mucho el 8 % de los choques; con 0,99 y h = 10 evita el 61 % con un 3,9 % de paradas innecesarias. Elegida: **r = 0,99, h = 10, paciencia 1**.
  - Examen (`analizar_parada.py`, 10 semillas). Choques sobre todos los escenarios; éxito sobre los factibles:

    | Nivel | Choques F_pert → alarma | p | Éxito F_pert → alarma | p | Paradas innecesarias | Imposibles sin chocar |
    |---|---|---|---|---|---|---|
    | 0 | 39,5 % → **16,2 %** | 1,3e-5 | 58,1 % → 56,1 % | 0,69 | 3,6 % | 7,2 % → 91,0 % |
    | 0,5 | 41,0 % → **17,4 %** | 7,1e-6 | 57,9 % → 56,6 % | 0,77 | 2,4 % | 4,8 % → 84,1 % |
    | 1 | 43,3 % → **18,4 %** | 4,7e-6 | 53,2 % → 51,6 % | 0,70 | 3,1 % | 6,6 % → 83,8 % |

  - Salta en el 28–31 % de los episodios; en ellos F_pert solo iba a chocar en el 90–93 % y a completar en el 6–9 %. Antelación al choque: mediana 0,9 s (p25–p75: 0,7–1,1 s; ≥ 1 s en el 40 %). Comprobación: los episodios sin alarma son idénticos a los de F_pert (0 diferencias).
  - AUC con el protocolo del experimento 02 (`F_pert_mundo`, 10 semillas): choque con 1 s de aviso **0,633 ± 0,046** (JEPA 0,528, física 0,501); escenario imposible 0,868 ± 0,045 (0,713 y 0,497); perturbación no modelada 0,543 ± 0,011 (la física, 0,840).
- **Escudo recalibrado: no mejora.**
  - Calibración (biblioteca): r = 0,99 → 70,08 % (h = 10) y 70,17 % (h = 3); r = 0,999 y 0,9999 → 70,17 %, igual que sin escudo (70,17 %). `elegir_umbral.py` eligió 0,999 / h = 10 por empate, así que se examinó.
  - Examen (`analizar_parada.py --cond escudo`): idéntico a F_pert en los tres niveles (éxito y choques iguales, p = 1). Interviene en el 9–11 % de los episodios, en los que F_pert iba a chocar en el 98 %, pero no evita ninguno.
- **Conclusión:** el modelo sirve para avisar y parar, no para corregir la conducción. La alarma salta antes (r = 0,99) y deja el vehículo parado; el escudo solo interviene con riesgo muy alto y devuelve el control a F_pert.

## Riesgos

- Con horizontes de 20 s, MPPI puro probablemente no llegue al objetivo. Por eso el coste usa la cabeza de distancia al objetivo y un horizonte corto con replanificación.
- El escudo imagina manteniendo la acción 1 s; la política real la cambiaría. Si el riesgo con la acción mantenida no distingue bien, el escudo intervendrá de más.
- Un único modelo del mundo (semilla 0) para las 10 semillas de F_pert.
