# Experimento 20 · Fuera del simulador propio: el mismo vehículo en otro motor de física

**Pregunta:** ¿qué pasa con el mejor modelo cuando el vehículo se mueve con una física que no escribimos nosotros, y aporta ahí algo lo que aprende sin etiquetas?

**De dónde sale.** Es la primera de las tres vías pedidas el 28 de noviembre. El experimento 16 mostró que en nuestro simulador un modelo aprendido apenas tiene margen: el planificador imagina con la misma física de bicicleta con la que se mueve el vehículo, así que su modelo escrito a mano ya es casi exacto por construcción. Para saber si un modelo del mundo aprendido sirve hay que medir donde ese modelo a mano deja de coincidir con el mundo.

## La otra física (`src/headland_rl/envs/fisica_mujoco.py`)

- **Motor:** MuJoCo (de Google DeepMind, de código abierto). El vehículo es un sólido de unos 560 kg con cuatro ruedas que ruedan y deslizan sobre el suelo: dirección Ackermann en las dos delanteras, tracción en las traseras con el par limitado, masa e inercia, agarre finito, pendiente y resistencia a rodar.
- **Lo que no cambia:** el mapa, las colisiones, el cambio de marcha, el retardo y la zona muerta de la orden, y las constantes de tiempo de los lazos de bajo nivel. El planificador, el filtro y las políticas son los de siempre: imaginan con el modelo de bicicleta y no saben nada de esta física.
- **Lo que deja de aplicarse:** la dinámica no modelada del modelo de bicicleta (deslizamiento, subviraje, holgura) y la reservada. Aquí lo imprevisto lo pone la física.
- **Terreno** (sorteado en cada episodio a partir de su semilla):

  | Condición | Agarre | Pendiente | Además |
  |---|---|---|---|
  | `mj0` (firme) | 1,0 | 0° | |
  | `mj1` (campo) | 0,5–0,9 | 0–6° | resistencia a rodar |
  | `mj2` (campo difícil) | 0,3–0,6 | 4–10° | resistencia a rodar |
  | `mj1s` | como `mj1` | | con ruido de sensores |

- **Comprobado** (`tests/test_otra_fisica.py`): en recta alcanza la velocidad pedida; en un giro estacionario de 25° el radio es de 3,76 m frente a los 3,62 m del modelo de bicicleta; parado en pendiente no se mueve.
- **Lo que esta física no es:** no modela la deformación del neumático ni del suelo, ni la suspensión. A 0,83 m/s y en suelo firme se parece mucho al modelo de bicicleta. Las magnitudes del vehículo salen de la ficha del Twizy, no de medidas. Es otro simulador, no el vehículo real.

## Primera medida (28 nov 2026): una política sola

`F_pert` (un alumno, sin planificador), conjunto de desarrollo `dev_set_v2`, 537 posibles de 600:

| Física | Completadas | Escenarios con choque |
|---|---|---|
| Bicicleta, sin dinámica no modelada (`nivel0`) | 69,1 % | 33,8 % |
| MuJoCo, firme (`mj0`) | 62,9 % | 38,3 % |
| MuJoCo, campo (`mj1`) | 63,1 % | 37,5 % |
| MuJoCo, campo difícil (`mj2`) | 58,5 % | 42,2 % |

La otra física cuesta a una política sola 6 puntos en suelo firme y 11 en campo difícil.

Una primera versión del modelo dejaba deslizarse al vehículo parado en pendiente (2 cm/s). Con el lazo de velocidad corregido, que es el que se usa en todo lo que sigue, el vehículo parado no se mueve; las cifras de esa primera versión (61,1 % y 52,3 %) no valen.

## Qué se mide y cómo se lee (fijado el 28 nov 2026, antes de lanzar el planificador)

- **Conjunto:** `dev_set_v2`. Condiciones `mj0`, `mj1`, `mj2` y `mj1s`. Comparaciones escenario a escenario (McNemar exacto).
- **Modelos:**

  | Nombre | Qué es |
  |---|---|
  | `clasico` | Hybrid A* y seguidor |
  | `fpert` | una política sola |
  | `oct_sin` | la octava ronda sin la corrección aprendida mientras conduce (`residuo=0`) |
  | `octava` | el mejor modelo: con la corrección lineal aprendida sin etiquetas |
  | `hiba` | la octava con la base aprendida del experimento 16 en los actuadores |

- **P1 · ¿Aguanta el mejor modelo otra física?** Se informa de lo que completa y choca la octava en cada condición, junto a lo que hace en nuestro simulador (`base`: 93,1 % y 0,3 %). Sin umbral: es una medida.
- **P2 · ¿Sigue valiendo la pena planificar?** "Sí" si la octava completa más que `fpert` y que `clasico` con p < 0,05 en `mj1`.
- **P3 · ¿Aporta lo que aprende sin etiquetas?** Juntando `mj1` y `mj2`:
  - **la corrección lineal aporta** si `octava` completa al menos 1,5 puntos más que `oct_sin` con p < 0,05, o choca en menos escenarios con p < 0,05;
  - **la base aprendida aporta** si `hiba` cumple lo mismo frente a `octava`.
- **Si P3 sale positiva** para alguna pieza, se confirma una sola vez en `eval_set_v3` con `mj1` y `mj2` (no se ha usado con esta física) y el mismo criterio.
- **Si sale negativa,** se dice así: tampoco en otra física lo aprendido mejora al modelo a mano, y se informa de cuánto margen quedaría (lo que pierde la octava respecto a nuestro simulador).
- **Lo que no se hace aquí:** reentrenar políticas en MuJoCo ni un benchmark público de aparcamiento. Lo primero mediría otra cosa (adaptarse, no transferir) y lo segundo necesita políticas que vean obstáculos desde el vehículo (vía 5 de la revisión del 25 de noviembre).

## Resultado (28 nov 2026; `analizar.py`)

`dev_set_v2`, 537 posibles de 600. Maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Modelo | `mj0` (firme) | `mj1` (campo) | `mj2` (campo difícil) | `mj1s` (campo y ruido) |
|---|---|---|---|---|
| `clasico` | 47,7 % (44,5 %) | 48,2 % (46,8 %) | 51,2 % (42,2 %) | 48,4 % (45,5 %) |
| `fpert` | 62,9 % (38,3 %) | 63,1 % (37,5 %) | 58,5 % (42,2 %) | 65,0 % (37,0 %) |
| `oct_sin` | 90,9 % (3,8 %) | **90,9 %** (4,8 %) | **83,1 %** (11,0 %) | 92,0 % (3,0 %) |
| `octava` | 89,9 % (4,2 %) | 88,8 % (5,2 %) | 73,6 % (12,0 %) | 92,7 % (2,0 %) |
| `hiba` | 89,2 % (2,5 %) | 88,3 % (4,0 %) | 70,8 % (11,2 %) | 88,6 % (2,8 %) |

En nuestro simulador (`base`), la octava completa el 93,1 % y choca en el 0,3 %.

- **P1 · El mejor modelo aguanta en maniobras, no en seguridad.** En suelo firme y de campo pierde 3–4 puntos, pero pasa de chocar en el 0,3 % de los escenarios al 4–5 %. En campo difícil completa el 73,6 % y choca en el 12 %.
- **P2 · Planificar sigue valiendo la pena: sí.** En campo, la octava completa 25,7 puntos más que una política sola y 40,6 más que la solución clásica (p < 0,0001 en los dos casos), y choca en el 5 % de los escenarios en lugar del 37–47 %.
- **P3 · Lo que aprende sin etiquetas no aporta aquí, y una pieza perjudica.**
  - **La corrección lineal que aprende mientras conduce resta.** Juntando campo y campo difícil, la octava completa 5,8 puntos menos que la misma sin corrección (27 escenarios a favor y 89 en contra, p < 0,0001). Casi todo está en el campo difícil (−9,5 puntos); en firme y en campo, −0,9 y −2,0, sin significación. En choques no hay diferencia. En nuestro simulador esa misma corrección sumaba 3,3 puntos con ruido y dinámica desconocida.
  - **La base aprendida del experimento 16 no aporta:** −1,7 puntos frente a la octava (p = 0,08) y los mismos choques (35 / 47, p = 0,22). Con ruido de sensores vuelve a perder (−4,1 puntos, p = 0,0003), como en el experimento 18.
- **Según lo fijado, P3 es negativa y no se confirma nada en un examen.**
- **Lo que significa:**
  - En otra física sí hay margen para un modelo aprendido: hasta 20 puntos de maniobras y 12 puntos de choques en campo difícil. En nuestro simulador no lo había.
  - Las dos piezas aprendidas que tenemos no lo aprovechan. Las dos se diseñaron y se ajustaron con los efectos que escribimos nosotros (deslizamiento proporcional a la velocidad, deriva en una dirección fija); cabe que en una física con pendiente y agarre finito esos términos se ajusten a otra cosa, pero no se ha comprobado.
  - No se sabe todavía por qué la corrección lineal resta tanto en campo difícil. Hipótesis sin comprobar: se ajusta en los primeros segundos, mientras el vehículo acelera cuesta arriba o cuesta abajo, y lo que aprende ahí no vale para el resto de la maniobra.
  - En esta física, el mejor de los modelos probados es la octava sin la corrección. Es una observación con el conjunto de desarrollo, no una regla fijada de antemano.

## Uso

```bash
# una política sola y la solución clásica (ligero)
EVAL=data/eval/dev_set_v2.json RAIZ=runs/fisica20 bash experiments/11_robustez/examen.sh 10 "mj0 mj1 mj2 mj1s" "fpert clasico"

# CESGA: el planificador (16 tareas)
sbatch --job-name=f20 --array=0-16 --export=ALL,TAREAS=cluster/tareas/fis20_dev.txt cluster/lote.sbatch
uv run python experiments/20_otra_fisica/analizar.py
```

Los resultados quedan en `runs/fisica20/<modelo>/<condición>/exam_dev_set_v2/`. MuJoCo se instala aparte (`uv pip install mujoco`).
