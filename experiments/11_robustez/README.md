# 11 · Examen de robustez

**Pregunta.** El mejor modelo (experimento 10, quinta ronda) completa el 95 / 92 / 87,5 % de las maniobras posibles. ¿Cuánto de eso se mantiene cuando el examen incluye lo que hasta ahora dejaba fuera?

La revisión del 17 de noviembre encontró que el examen no cubría:

| Lo que faltaba | Cómo se añade aquí |
|---|---|
| **Giros a izquierdas** | La mitad de los escenarios del examen nuevo llevan `mirror`: el mundo real es el reflejo (x → −x) del simulado. |
| **Ruido en los sensores** | `--sensor-level 1`: ruido en posición (2 cm), rumbo (0,3°), velocidad (0,02 m/s) y volante (0,3°). El modelo ya no lee el estado exacto, solo lo medido. |
| **Dinámica desconocida** | `--reservada-level 1`: seis efectos que ni el entrenamiento ni el filtro conocen (`src/headland_rl/envs/reservada.py`). |
| **Seguir por la calle** | `--calle 3`: tras llegar, un seguidor sencillo debe avanzar 3 m calle adentro sin tocar las filas. |
| **Límite de 5 tramos** | El resumen da también el éxito contando solo las maniobras de 5 tramos o menos. |
| **Examen reutilizado** | `data/eval/eval_set_v2.json`: 600 escenarios nuevos (semilla 2027), frente a los 300 de `eval_set_v1`. |

## Cómo funciona cada pieza

- **Giro a izquierdas.** El vehículo y el viñedo son simétricos, así que un giro a izquierdas es el reflejo de uno a derechas. El simulador sigue trabajando en el marco de siempre; lo que cambia de lado son los efectos con signo de la dinámica reservada (ruedas descentradas, tope de giro más corto a un lado, dirección de la deriva). `tests/test_robustez.py` comprueba la simetría de la dinámica y que esos efectos cambian de lado. **Consecuencia:** sin dinámica reservada, un giro a izquierdas da exactamente lo mismo que su reflejo; la diferencia solo puede aparecer con ella. En el vehículo real, el reflejo se aplica a lo que se mide y a la orden de volante.
- **Dinámica reservada**, con sus máximos (nivel 1; decisión provisional, sin medidas del Twizy). Cada efecto se activa con probabilidad 1/2, como en la dinámica no modelada.

  | Efecto | Máximo |
  |---|---|
  | Ruedas descentradas | ±2° |
  | Velocidad de giro del volante limitada | entre 60 y 25 °/s |
  | Tope de giro más corto a un lado | 20 % |
  | El vehículo avanza más de lo que marcan las ruedas | 15 % |
  | Deriva lateral cuesta abajo, en cualquier dirección | 5 cm/s |
  | Sacudidas aleatorias del rumbo (terreno irregular) | 2 °/s |

- **Ruido de sensores.** Ruido blanco en cada medida. El Twizy lleva un GNSS-RTK de doble antena; los valores son algo peores que la hoja de datos. El planificador, el filtro y el seguidor clásico leen ahora `estado_medido()`, no el estado real.
- **Recalibrar el filtro.** El filtro compara cada medida con la anterior. Con ruido, atribuye al vehículo lo que es ruido de dos medidas. Corrección: su tolerancia pasa de σ a √(σ² + 2·ruido²), con el ruido de la hoja de datos (`sens=1` en el planificador). No hay nada que ajustar a mano.
- **Seguir por la calle.** Un seguidor de mirada adelantada (2 m) sobre el eje de la calle, a 0,5 m/s, con la misma dinámica y los mismos sensores del episodio. No está ajustado a nada. El éxito de siempre no cambia: esto es una columna aparte (`success_calle`).

## Protocolo (fijado el 17 de noviembre, antes de examinar)

- **Examen:** `eval_set_v2`, dinámica no modelada de nivel 0,5 (la del entrenamiento), `--calle 3`.
- **Condiciones:** `base`, `sensores` (nivel 1), `reservada` (nivel 1) y `ambas`.
- **Modelos:**
  - el mejor modelo (`recup_atras`, con el alumno de la repetición 0);
  - F_pert (repetición 0), como referencia de una política sola;
  - la solución clásica con el vehículo medio.
- **Elección de `sens`:** en 48 escenarios de la biblioteca de entrenamiento, con ruido de nivel 1. Se usa `sens=1` salvo que complete menos maniobras que `sens=0`.
- **Medidas:** maniobras posibles completadas (como siempre), con 5 tramos o menos y siguiendo por la calle; choques; y, con dinámica reservada, giros a izquierdas frente a giros a derechas.
- **Criterio.** El resultado "se sostiene" en una condición si el mejor modelo:
  - pierde menos de 5 puntos de maniobras completadas respecto a `base` (comparación escenario a escenario, McNemar),
  - y sigue por encima de F_pert en esa misma condición.
- **Sin ajustar nada al examen nuevo.** Si algo se cambia tras ver estos resultados, se elige con escenarios de entrenamiento y se dice.

## Uso

```bash
bash experiments/11_robustez/examen.sh
```

```bash
uv run python experiments/11_robustez/analizar.py
```

En el CESGA: `sbatch --array=0-3 cluster/robustez.sbatch` (una condición por tarea).

## Límites de este examen

- Las magnitudes de la dinámica reservada y del ruido son provisionales: no hay medidas del Twizy.
- El ruido es blanco. Un GNSS real tiene además errores lentos que duran segundos.
- "Seguir por la calle" depende del seguidor elegido; con otro controlador el porcentaje cambiaría.
- Las paredes laterales del simulador y el vehículo de anchura fija siguen como estaban.

## Fin de calle oblicuo (17 nov, fijado antes de medir)

Hasta ahora todas las filas acababan a la misma altura y la cabecera era una franja perpendicular a ellas. En una parcela triangular o trapezoidal no es así: las filas acaban escalonadas sobre una recta oblicua.

- **Qué se ha añadido** (`CropParams.end_angle_deg`): la fila cuyo centro está en x acaba en y = x·tan(ángulo). La cabecera es la franja paralela a esa recta, y su anchura se mide en perpendicular (así un ángulo no la estrecha). La entrada de la calle de destino queda sobre la recta: más adelante que la salida con ángulo positivo, más atrás con ángulo negativo. Con ángulo cero, el simulador es exactamente el de siempre (`tests/test_oblicuo.py`).
- **Quién conoce el ángulo.** El simulador interno del planificador y el planificador clásico lo conocen (sale del mapa). Las políticas no: reciben los mismos 3 números de geometría de siempre y nunca han visto un destino que no esté a la altura de la salida.
- **Qué se mide, sin reentrenar nada:** los 600 escenarios del examen nuevo con el fin de calle a ±10°, ±20° y ±30°, volviendo a decidir con Hybrid A* cuáles son posibles. Perturbaciones medias. Modelos: séptima y quinta ronda, F_pert, la red destilada y la solución clásica.
- **Qué se espera:** que el planificador aguante mejor que una política sola, como pasó con otros tamaños de vehículo, y que todos pierdan más cuanto mayor sea el ángulo. Es una medida, no tiene criterio de aprobado: sirve para decidir si hace falta reentrenar con el ángulo variado.

```bash
sbatch --array=0-5 --cpus-per-task=64 --mem=64G --export=ALL,TAREAS=cluster/tareas/oblicuo_derivar.txt cluster/lote.sbatch
sbatch --array=0-5 --export=ALL,TAREAS=cluster/tareas/oblicuo_examen.txt cluster/lote.sbatch
```

```bash
uv run python experiments/11_robustez/figura_oblicuo.py
```

### Resultado (17 nov)

Maniobras posibles completadas (entre paréntesis, escenarios con choque). Perturbaciones medias.

| Fin de calle | Posibles | Séptima ronda | Quinta ronda | F_pert | Red destilada | Clásica |
|---|---|---|---|---|---|---|
| −30° | 565 | 57,9 % (0 %) | 57,3 % (0 %) | 12,9 % (65 %) | 11,9 % (12 %) | 47,8 % (41 %) |
| −20° | 554 | 82,9 % (0 %) | 82,9 % (0 %) | 22,9 % (61 %) | 20,4 % (15 %) | 50,9 % (41 %) |
| −10° | 543 | 91,2 % (0 %) | 90,6 % (0 %) | 46,8 % (48 %) | 40,3 % (15 %) | 49,4 % (43 %) |
| 0° | 541 | 93,5 % (0,2 %) | 93,7 % (0 %) | 68,6 % (33 %) | 73,8 % (6 %) | 43,4 % (47 %) |
| +10° | 541 | 92,8 % (0 %) | 92,6 % (0 %) | 25,9 % (69 %) | 45,8 % (20 %) | 41,8 % (50 %) |
| +20° | 554 | 80,5 % (0 %) | 80,7 % (0 %) | 9,4 % (80 %) | 19,9 % (45 %) | 40,3 % (48 %) |
| +30° | 555 | 71,7 % (0,2 %) | 71,2 % (0 %) | 1,3 % (86 %) | 8,1 % (59 %) | 35,9 % (50 %) |

- **Se cumple lo esperado.** El planificador aguanta mejor que una política sola, y todos los que no conocen el ángulo pierden más cuanto mayor es.
- **Hasta ±10° el planificador pierde 1–2 puntos** en los escenarios posibles en ambos exámenes (p = 0,05 y p = 0,36). Con ±20° pierde 9–13 y con ±30°, 22–33.
- **No choca** (1 choque en 3.568 episodios): lo que no resuelve lo deja parado o a medias.
- **La política principal sola** acabaría, según el simulador interno, el 61 % con 0°, el 20–49 % con ±10° y el 0–12 % con ±30°. El resto lo pone el planificador encadenando políticas.
- **La clásica no nota el ángulo** porque planifica con el mapa real. Con −30° resuelve 86 de los 238 fallos del planificador, y con +30°, 44 de 157.
- **Decisión:** el modelo actual vale hasta unos 10°. Para más, hay que entrenar políticas con el ángulo variado: experimento 13 (`experiments/13_oblicuo/`).
