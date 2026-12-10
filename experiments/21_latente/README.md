# Experimento 21 · Un modelo del mundo latente con valor, entrenado en otra física

**Pregunta:** un modelo del mundo aprendido de principio a fin, que imagina en un espacio latente (al estilo TD-MPC2), ¿conduce en MuJoCo mejor que el planificador que imagina con el modelo escrito a mano?

**De dónde sale.** Es la vía 3 de la revisión del 25 de noviembre ("el experimento 04 bien hecho"), pedida el 30 de noviembre. El experimento 20 mostró que en MuJoCo el mejor modelo choca en el 4–12 % de los escenarios y que ahí sí hay margen para un modelo aprendido. Falta la comparación que pediría un revisor: un modelo del mundo latente estándar.

## Qué se construye (`tdmpc.py`)

Una versión pequeña de TD-MPC2 [TDMPC2], para procesador (en el CESGA no hay torch con tarjeta gráfica en el proyecto):

- **Codificador:** la observación (12 números del vehículo y el destino, más los 7 parámetros reales del vehículo y del viñedo) pasa a un estado latente de 128 números.
- **Dinámica latente:** predice el latente siguiente a partir del latente y la orden.
- **Recompensa, final de episodio y valor:** tres cabezas sobre el latente. El valor ("cuánto se va a ganar desde aquí") es un conjunto de 3 redes.
- **Política:** propone órdenes a partir del latente.
- **Todo se entrena junto,** sin reconstruir la observación: el latente predicho debe coincidir con el del paso siguiente, y con él deben poder predecirse recompensa, final y valor.
- **Al conducir planifica en el latente (MPPI):** imagina 3 pasos (0,3 s) con 256 secuencias de órdenes, 16 de ellas propuestas por la política, y más allá de esos 3 pasos usa el valor. Es lo que le faltaba al experimento 04, que miraba 2 s sin valor ni política.
- **Lo que no tiene:** ni el modelo de bicicleta, ni el filtro, ni las 80 políticas, ni la comprobación geométrica de choques. Que una orden lleva a chocar lo tiene que aprender.

Tamaños respecto al TD-MPC2 publicado: latente 128 (512), capas de 128 (512), 3 redes de valor (5), 256 muestras y 4 iteraciones al planificar (512 y 6). El horizonte (3) y el resto de ajustes son los publicados. El descuento es 0,995, el de las políticas PPO.

## Cómo se entrena (`entrenar.py`)

- **Dónde:** en MuJoCo, con los mismos 1 936 escenarios de entrenamiento que `E_pert` (`joint_v1`), su misma recompensa y la dinámica no modelada de nivel 0,5 (aquí solo actúan el retardo y la zona muerta). El terreno se sortea en cada episodio entre el nivel 0 y el 2 (`terreno_rango`).
- **Quién recoge datos** (32 núcleos: 8 para aprender y 24 conductores):
  - 20 conductores planifican con el modelo del momento. La mitad de sus episodios empieza en la salida y la otra mitad en un punto al azar del camino guía, para que vean pronto el final de la maniobra;
  - 3 conductores de demostración: una política `E_pert` (la de una semilla al azar en cada episodio) con ruido, en MuJoCo. Cada uno da 150 000 pasos y después pasa a planificar como los demás (sin ese tope, por ser mucho más rápidos, sus datos serían tres de cada cuatro);
  - 1 conductor de evaluación: planifica sin ruido desde la salida real. Da la curva de aprendizaje.
- **Presupuesto, fijado de antemano:** 3 semillas; cada una, un trabajo de 5,3 horas (unos 5 millones de pasos; una política PPO usa 10 millones). Se examina el modelo del final, sin elegir entre puntos intermedios.
- **Única ampliación admitida:** si en la curva del conductor de evaluación la última hora supera a la anterior en más de 3 puntos, se alarga una vez con otro trabajo igual, en las tres semillas.
- **Si no aprende** (menos del 10 % de maniobras completadas en la curva al acabar): se admite una sola tanda más, con los cambios escritos aquí antes de lanzarla.

## Con qué se compara (fijado el 30 nov 2026, antes de entrenar)

Conjunto de desarrollo `dev_set_v2` (537 posibles de 600), condiciones `mj0`, `mj1`, `mj2` y `mj1s` del experimento 20. Comparaciones escenario a escenario (McNemar exacto).

| Nombre | Qué es | Estado |
|---|---|---|
| `lat_plan` | el modelo latente planificando | nuevo, 3 semillas |
| `lat_pi` | su política sola, sin planificar | nuevo, las mismas 3 semillas |
| `ppo_mj` | una política PPO sola afinada en MuJoCo: `E_pert` con 5 millones de pasos más (`E_pert_mj`) | nuevo, 3 semillas |
| `fpert`, `clasico`, `oct_sin`, `octava` | los del experimento 20, sin reentrenar | ya medidos |

De cada modelo nuevo, la cifra principal es la de la **semilla mediana** por maniobras completadas juntando `mj1` y `mj2`; se dan también las otras dos.

- **P1 · ¿Supera al planificador con el modelo a mano?** Juntando `mj1` y `mj2`, `lat_plan` frente a `octava` (el mejor modelo) y frente a `oct_sin` (el que mejor fue en MuJoCo):
  - **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05;
  - **no llega** si completa menos con p < 0,05;
  - **empata** en otro caso. Se dice aparte si choca menos o más.
- **P2 · ¿Aporta imaginar en el latente?** "Sí" si `lat_plan` completa al menos 1,5 puntos más que `lat_pi` (misma semilla, la mediana) con p < 0,05 juntando `mj1` y `mj2`, o choca en menos escenarios con p < 0,05.
- **P3 · ¿Aporta el modelo del mundo frente a aprender sin modelo en la misma física?** Lo mismo, `lat_plan` frente a `ppo_mj`.
- **Si P1 sale "supera",** se confirma una sola vez en `eval_set_v3` con `mj1` y `mj2` (no se ha usado con esta física) y el mismo criterio.

**Ventajas que se le dan al modelo latente, y que hay que recordar al leer el resultado:**

- se entrena en MuJoCo, con terrenos de la misma familia que los del examen; la octava y sus políticas no han visto esta física;
- recibe los parámetros reales del vehículo (batalla, giro máximo, constantes de tiempo); la octava los estima mientras conduce;
- cuenta con demostraciones de políticas ya entrenadas.

Por eso un "no llega" sería un resultado firme, y un "supera" habría que leerlo junto a `ppo_mj`, que tiene las dos primeras ventajas y parte de una política ya entrenada.

**Lo que no se hace aquí:** modelo latente con percepción (vía 4), ni mantener la física y aprender solo el residuo con datos de MuJoCo (pendiente de decidir).

## Segunda tanda (cambios fijados el 30 nov 2026, antes de lanzarla y antes de examinar la primera)

**Por qué.** A las 3,5 horas la primera tanda completaba el 5–10 % de las maniobras de su curva, sin tendencia. Diagnóstico con los pesos y los episodios recientes de la semilla 1 (no con el conjunto de desarrollo):

- **el modelo no predice el movimiento:** su error a un paso (0,00029) es igual o peor que el de "no cambia nada" (0,00025). En 0,1 s el vehículo se mueve 8 cm como mucho;
- **no prevé los finales:** a una llegada (+100) le predice +3; a un choque (−42), entre −1 y −3,5; y les da una probabilidad de final de 0,14–0,27;
- **el planificador cambia de sentido en el 19 % de los pasos** (las demostraciones, en el 2 %): el vehículo pasa el 52 % del tiempo parado y la mayoría de los episodios acaba por tiempo agotado.

**Se lanza solo si** la primera tanda acaba por debajo del 10 % (media de las tres semillas en la última hora de la curva), como estaba fijado. La primera tanda se examina igualmente y se informa tal cual.

**Lanzada el 30 nov 2026.** La primera tanda acabó con el 9,2 %, el 8,6 % y el 10,5 % en la última hora de la curva (semillas 0, 1 y 2; 141, 139 y 153 episodios): media 9,4 %, por debajo del 10 %. Es un margen estrecho: con la semilla 2 sola no se habría lanzado.

**Los tres cambios** (`--tanda 2` en `entrenar.py`; todo lo demás, igual):

1. **Decidir cada 0,5 s en vez de cada 0,1 s.** Cada orden se mantiene 5 pasos del simulador (`repetir=5`), al entrenar y al conducir. El modelo aprende transiciones de 0,5 s (hasta 40 cm), el horizonte de 3 decisiones pasa a ser 1,5 s y un cambio de marcha (1 s parado) cabe dentro de lo imaginado. Es el mismo periodo con el que decide la octava. El descuento por decisión es 0,995⁵ = 0,975. Las demostraciones también se dan así (la política `E_pert` decide cada 0,5 s).
2. **La dinámica predice el cambio, no el estado entero** (`residual`): el latente siguiente es el actual más una corrección, y arranca siendo "no cambia nada".
3. **Los finales pesan 5 veces más** en la pérdida de la recompensa y en la del final de episodio (`w_fin=5`).

- **Presupuesto:** el mismo. 3 semillas, un trabajo de 5,3 horas cada una, modelo del final.
- **Demostraciones:** 60 000 decisiones por conductor de demostración (300 000 pasos del simulador; en la primera tanda, 150 000).
- **Nombres:** `runs/latente21b/`, modelos `lat2_plan` y `lat2_pi`. Las preguntas P1–P3 y sus umbrales no cambian; se responden con la tanda que mejor curva de entrenamiento tenga (la segunda, si supera a la primera en la última hora de la curva), y se informa de las dos.
- **No habrá tercera tanda** dentro de este experimento.

## Resultado de la primera tanda (30 nov 2026)

`dev_set_v2`, 537 posibles. Maniobras posibles completadas y, entre paréntesis, escenarios con choque. `mj1` y `mj2` juntas.

| Modelo | Semilla 0 | Semilla 1 | Semilla 2 | Mediana |
|---|---|---|---|---|
| `lat_plan` | 9,0 % (31,4 %) | 4,5 % (17,0 %) | 0,7 % (39,9 %) | **4,5 % (17,0 %)** |
| `lat_pi` | 0,7 % (62,8 %) | 1,2 % (65,8 %) | 0,7 % (38,8 %) | 0,7 % (38,8 %) |
| `ppo_mj` | 55,3 % (44,2 %) | 58,2 % (44,6 %) | 56,3 % (44,6 %) | 56,3 % (44,6 %) |
| `clasico` | | | | 49,7 % (44,5 %) |
| `fpert` | | | | 60,8 % (39,8 %) |
| `oct_sin` | | | | 87,0 % (7,9 %) |
| `octava` | | | | 81,2 % (8,6 %) |

La tabla por condición sale de `analizar.py`. Las cuatro condiciones dan lo mismo en `lat_plan`.

- **P1: no llega, y choca más.** Frente a `octava`, −76,7 puntos (2 escenarios a favor, 826 en contra; p ≈ 0) y choques 17,0 % frente a 8,6 % (p = 5·10⁻¹⁰). Frente a `oct_sin`, −82,5 puntos y 17,0 % frente a 7,9 %.
- **P2: sí.** Planificando completa 3,3 puntos más que su política sola (41 / 6, p = 2·10⁻⁷) y choca en el 17 % en vez del 66 %. La política sola no sirve: casi siempre choca.
- **P3: "sí" según la regla escrita, pero no es una ventaja.** Choca en menos escenarios que `ppo_mj` (17 % frente a 45 %, p ≈ 0), y la regla daba el "sí" con eso. Completa 51,9 puntos menos (3 / 560): choca menos porque apenas avanza. La regla debió exigir además no completar menos; se deja como estaba y se dice aquí.
- **Las semillas no coinciden:** 9,0 %, 4,5 % y 0,7 %, con curvas de entrenamiento parecidas (8–11 % en la última hora). La curva se mide en los escenarios de entrenamiento, más fáciles en media que los de desarrollo.
- **Ampliación:** no procede. La curva de la última hora no supera a la anterior en 3 puntos (11 %, 10 % y 12 % entre las horas 4 y 5; 8 %, 10 % y 11 % después).
- **De paso, `ppo_mj`:** afinar `E_pert` en MuJoCo con el estado privilegiado no mejora a `fpert`, que no ha visto esa física (−4,5 puntos, p = 0,004; choca más, p = 0,0004). Queda 25 puntos por debajo de `octava`.
- **Coste:** 58 ms por decisión en un núcleo.

**Lectura.** Con este presupuesto y este tamaño, un modelo latente estándar entrenado en la propia física del examen, con los parámetros reales y con demostraciones, no aprende la maniobra. El diagnóstico está en la sección anterior. La segunda tanda dirá si era cuestión del periodo de decisión.

## Resultado de la segunda tanda (30 nov 2026) y respuesta final

**Curva de entrenamiento** (última hora, escenarios de entrenamiento): 95 %, 93 % y 91 % en las tres semillas (primera tanda: 9 %). Las preguntas se responden con esta tanda, como estaba fijado. No procede ampliación (la última hora no supera a la anterior en 3 puntos).

`dev_set_v2`, 537 posibles. Maniobras posibles completadas y, entre paréntesis, escenarios con choque.

| Modelo | `mj0` | `mj1` | `mj2` | `mj1s` | `mj1` y `mj2` |
|---|---|---|---|---|---|
| `lat2_plan`, semilla 0 | 70,2 % (18,8 %) | 73,4 % (16,0 %) | 68,5 % (21,2 %) | 72,8 % (18,5 %) | 70,9 % (18,6 %) |
| `lat2_plan`, semilla 1 | 68,3 % (18,7 %) | 68,9 % (20,7 %) | 65,5 % (23,3 %) | 68,7 % (19,2 %) | 67,2 % (22,0 %) |
| `lat2_plan`, semilla 2 (mediana) | 70,4 % (20,2 %) | 70,0 % (19,8 %) | 69,5 % (21,5 %) | 71,3 % (20,8 %) | **69,7 % (20,7 %)** |
| `lat2_pi`, semilla 0 | 73,2 % (14,3 %) | 74,3 % (14,5 %) | 72,6 % (17,3 %) | 76,7 % (14,0 %) | 73,5 % (15,9 %) |
| `lat2_pi`, semilla 1 | 73,9 % (13,8 %) | 73,9 % (14,7 %) | 71,5 % (18,8 %) | 74,7 % (14,3 %) | 72,7 % (16,8 %) |
| `lat2_pi`, semilla 2 | 73,7 % (13,2 %) | 73,7 % (13,3 %) | 70,9 % (15,7 %) | 75,4 % (13,7 %) | 72,3 % (14,5 %) |
| `ppo_mj` (mediana) | 59,4 % (41,7 %) | 58,7 % (42,5 %) | 54,0 % (46,7 %) | 59,2 % (42,3 %) | 56,3 % (44,6 %) |
| `oct_sin` | 90,9 % (3,8 %) | 90,9 % (4,8 %) | 83,1 % (11,0 %) | 92,0 % (3,0 %) | 87,0 % (7,9 %) |
| `octava` | 89,9 % (4,2 %) | 88,8 % (5,2 %) | 73,6 % (12,0 %) | 92,7 % (2,0 %) | 81,2 % (8,6 %) |

- **P1: no llega, y choca más.** Frente a `octava`, −11,5 puntos (96 / 219, p = 3·10⁻¹²) y choques 20,7 % frente a 8,6 % (p = 2·10⁻¹⁸). Frente a `oct_sin`, −17,2 puntos (p = 2·10⁻²⁷) y 20,7 % frente a 7,9 %. En `mj2`, la condición más dura, la diferencia con `octava` en maniobras no es significativa (−4,1 puntos, p = 0,12), pero choca más (p = 5·10⁻⁶). No se confirma en `eval_set_v3`, que queda sin usar con esta física.
- **P2: no.** Planificando completa 2,6 puntos menos que su política sola (46 / 74, p = 0,013) y choca más (20,7 % frente a 14,5 %, p = 10⁻⁷). Pasa en las tres semillas. En la primera tanda era al revés, con un modelo que no funcionaba.
- **P3: sí, y esta vez de verdad.** +13,4 puntos sobre `ppo_mj` (202 / 58, p = 8·10⁻²⁰) y la mitad de choques (20,7 % frente a 44,6 %). Con su política sola, +16 puntos y un tercio de los choques.
- **Las semillas coinciden:** 67–71 % planificando, 72–74 % con la política sola.
- **De la curva al examen caen 23 puntos** (93 % en los escenarios de entrenamiento, 70 % en los de desarrollo). La causa está en la sección siguiente: los viñedos que no se parecen a los de entrenamiento.

**Lectura.**

- **El periodo de decisión era la causa.** Decidiendo cada 0,5 s, el mismo método con el mismo presupuesto pasa del 4,5 % al 70 %. No se puede separar cuánto se debe a cada uno de los tres cambios: se hicieron a la vez.
- **Es el mejor modelo aprendido de principio a fin en MuJoCo:** supera a `ppo_mj` (56 %), a `fpert` (61 %) y al planificador clásico (50 %), con la mitad de choques que los tres.
- **No alcanza al planificador con el modelo a mano,** aun con las tres ventajas que se le dieron. Le separan 11–17 puntos y, sobre todo, los choques: 21 % frente a 8 %.
- **Lo que aporta es el entrenamiento con modelo, no el imaginar al conducir.** Su política sola es mejor que el planificador latente y cuesta mucho menos por decisión.

## De dónde sale la caída entre entrenamiento y examen (análisis posterior, no fijado de antemano)

El conjunto de desarrollo tiene seis tipos de escenario. Solo `id` y `nominal` se parecen a los de entrenamiento; el resto tiene viñedos, vehículos o las dos cosas fuera de lo visto al entrenar. Maniobras posibles completadas y, entre paréntesis, escenarios con choque (`mj1` y `mj2` juntas):

| Modelo | `id` (240) | `ood_geometry` (238) | `ood_dynamics` (224) | `ood_joint` (236) | `feasibility_edge` (96) | `nominal` (40) |
|---|---|---|---|---|---|---|
| `lat2_plan`, semilla 0 | 90,8 % (5 %) | 58,8 % (25 %) | 73,7 % (20 %) | 52,5 % (22 %) | 78,1 % (24 %) | 100 % (0 %) |
| `lat2_plan`, semilla 1 | 91,7 % (5 %) | 49,2 % (30 %) | 75,0 % (17 %) | 49,6 % (30 %) | 63,5 % (34 %) | 97,5 % (2 %) |
| `lat2_plan`, semilla 2 (mediana) | 89,6 % (8 %) | 59,2 % (19 %) | 70,1 % (20 %) | 53,8 % (22 %) | 71,9 % (42 %) | 100 % (0 %) |
| `lat2_pi`, semilla 2 | 87,9 % (5 %) | 63,4 % (23 %) | 75,0 % (15 %) | 55,9 % (22 %) | 79,2 % (8 %) | 97,5 % (2 %) |
| `ppo_mj`, semilla 2 | 66,7 % (30 %) | 50,0 % (47 %) | 63,4 % (37 %) | 46,6 % (45 %) | 41,7 % (75 %) | 85,0 % (15 %) |
| `fpert` | 63,3 % (35 %) | 77,3 % (15 %) | 57,1 % (45 %) | 51,3 % (32 %) | 44,8 % (78 %) | 62,5 % (38 %) |
| `oct_sin` | 85,8 % (8 %) | 98,3 % (2 %) | 80,8 % (7 %) | 92,8 % (4 %) | 63,5 % (19 %) | 82,5 % (18 %) |
| `octava` | 80,0 % (10 %) | 93,7 % (4 %) | 70,1 % (10 %) | 89,0 % (5 %) | 61,5 % (12 %) | 77,5 % (22 %) |

- **No hay diferencia entre conducir al entrenar y en el examen.** En `id` completa el 90–92 %, lo mismo que su curva (91–95 %).
- **La caída es de generalización a viñedos no vistos.** En `ood_geometry` y `ood_joint` baja al 50–59 % y choca en el 19–30 %; la octava se queda en el 89–98 %. Ahí pierde 35–39 puntos (p < 10⁻¹⁹).
- **Con vehículos no vistos aguanta mejor:** en `ood_dynamics` empata en maniobras con `octava` (27 / 27), aunque choca más (p = 0,004), y queda 10,7 puntos bajo `oct_sin`.
- **En lo que se parece al entrenamiento supera a `octava`:** en `id`, +9,6 puntos (31 / 8, p = 0,0003) sin chocar más (13 / 19, p = 0,38). Frente a `oct_sin`, +3,8 puntos, no significativo (18 / 9, p = 0,12).
- **Cautela:** el desglose se miró después de ver el resultado, con la semilla mediana para las comparaciones. Sirve para explicar la caída, no como resultado confirmado. P1 no cambia.

## Uso

```bash
# CESGA: entrenar (3 semillas, 32 núcleos cada una) y la política PPO de control
sbatch --job-name=lat21 --array=0-2 --export=ALL,TAREAS=cluster/tareas/lat21_entrenar.txt cluster/lote.sbatch
sbatch --job-name=ppo21 --array=0-2 --export=ALL,COND=E_pert_mj,NO_EXAM=1 cluster/train.sbatch
# examen y análisis
sbatch --job-name=lat21e --array=0-8 --export=ALL,TAREAS=cluster/tareas/lat21_dev.txt cluster/lote.sbatch
uv run python experiments/21_latente/analizar.py
```

Los modelos quedan en `runs/latente21/seed_<n>/` y los exámenes en `runs/latente21/<modelo>/<condición>/exam_dev_set_v2/`.

## Con tarjeta gráfica (preparado el 1 dic 2026, sin entrenar todavía)

El tamaño pequeño del modelo era por la instalación (torch solo para procesador), no por el CESGA, que tiene nodos con A100. El entrenamiento ya admite las dos cosas:

- `--dispositivo cuda` (o `auto`): el aprendiz va en la tarjeta gráfica. Los conductores siguen en procesador, y los pesos que se publican y el `modelo.pt` final se guardan para procesador, así que el examen no cambia.
- `--ancho 512`: tamaño del latente y de las capas (128 por defecto; 512 es el del TD-MPC2 publicado).
- Sin estas opciones todo corre exactamente como en las dos tandas.

```bash
# CESGA: usa el entorno aparte .venv_gpu (torch con CUDA) y pide una A100
sbatch --array=0-2 --export=ALL,ARGS="--tanda 2 --ancho 512 --raiz runs/latente21c --horas 5.3" cluster/latente_gpu.sbatch
```

**Prueba de 9 minutos** (A100, segunda tanda, ancho 512, 30 conductores): corre de principio a fin y deja un `modelo.pt` cargable.

| | Segunda tanda (procesador, ancho 128) | Prueba con A100 (ancho 512) |
|---|---|---|
| Actualizaciones por segundo | 29 | 45–49 |
| Decisiones por segundo de cada conductor que planifica | unas 14 | unas 4 |

- **El aprendiz ya no es el límite, lo es conducir.** Planificar con la red grande en un núcleo cuesta unas 3–4 veces más por decisión, así que en 5,3 horas se recogerían unos 2 millones de decisiones en vez de 6.
- **Al aprendiz lo limita el procesador, no la tarjeta** (`perfil.py`). Una actualización tarda 12–13 ms con capas de 128 y de 512, y la A100 solo trabaja 4–6 de ellos: el resto es Python lanzando unas 600 operaciones pequeñas. El techo con este código es de unas 79 actualizaciones por segundo sin conductores (en procesador con 8 hilos y capas de 512, 11). Las 340 de la prueba sintética no eran una referencia justa: hacía muchas menos operaciones por actualización.
- **Dos ajustes que no cambian las cuentas:** Adam en una sola operación por paso (de 74 a 79) y leer solo los ficheros de datos nuevos. Con ellos la prueba de 9 minutos pasa de 24 229 a 26 308 actualizaciones (+9 %). Mirar las fechas de todos los ficheros, que parecía un freno, no lo era (0,01 s).
- **Para ir más rápido** habría que compilar la actualización (`torch.compile`) o usar lotes mayores, que la tarjeta admite casi sin coste. No se ha hecho: lo que limita el entrenamiento es conducir.
- Las cifras de la prueba incluyen el arranque; son orientativas.

**Antes de lanzar un entrenamiento así** hay que escribir aquí la pregunta y la regla, y saber si el uso de la tarjeta gráfica tiene coste o cupo para el grupo.

## Referencias

- [TDMPC2] Hansen, Su y Wang, "TD-MPC2: Scalable, Robust World Models for Continuous Control", ICLR 2024.
