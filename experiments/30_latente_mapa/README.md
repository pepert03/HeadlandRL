# Experimento 30 · Un modelo del mundo que ve el viñedo: un mapa de lo que hay alrededor en lugar de 3 números

**Pregunta:** el modelo del mundo latente recibe el viñedo como 3 números sacados del mapa (separación entre filas, ancho de cabecera y calles hasta el destino). Ese esquema solo sabe describir viñedos de una forma. Si en su lugar ve un mapa de lo que hay ocupado a su alrededor, ¿conduce igual de bien? ¿Y aguanta mejor formas de parcela que los 3 números no saben describir y que nadie le ha enseñado?

**De dónde sale.** Vía 2 del análisis del 7 de diciembre de 2026 (qué queda escrito a mano en el modelo del mundo), pedida ese día con "Mientras tanto, prepara la vía 2". La vía 1 es el experimento 29 (el vehículo, con memoria).

## Qué se sabe antes de empezar

- **El viñedo entra hoy con un esquema fijo:** filas rectas y paralelas, cabecera de ancho constante y paredes laterales siempre a 2 m. Lo que no cabe en esos 3 números, el modelo no lo puede saber.
- **El fin de calle oblicuo ya exigió reentrenar** (experimento 13): sin haberlo visto, el mejor modelo de entonces perdía 9–13 puntos con ±20° y 22–33 con ±30°. El ángulo no se añadió como número: se deduce de dónde queda el destino.
- **El modelo latente de referencia** (`lat4_pi`, experimento 23: 3 números, vehículo real, viñedos rectos) completa el 89,1 / 86,1 / 89,1 % en `dev_set_v2` (`mj1` y `mj2` juntas). Nunca ha visto un fin de calle oblicuo.
- **JEPA ya se probó** (experimento 8) y no aportó: la entrada eran números limpios y casi no quedaba nada que predecir. Con una entrada rica, como un mapa, vuelve a tener sentido.

## Qué se construye (fijado el 7 dic 2026, antes de lanzar)

Lo mismo que el experimento 23 (modelo pequeño, segunda tanda, vehículo real, 3 semillas, 5,3 horas, modelo del final) con dos cambios: una biblioteca de entrenamiento con más formas y **de dónde saca el modelo el viñedo** (`tdmpc.py`, opción `mapa`).

- **Los 3 números del viñedo se tapan:** en la observación valen siempre 0,5.
- **A cambio, el codificador recibe un mapa local de ocupación** (`src/headland_rl/envs/mapa.py`):
  - una rejilla de 32 × 32 celdas de 0,5 m (16 m × 16 m), centrada en el vehículo y girada con él;
  - cada celda dice qué parte de su superficie está ocupada: filas de viñas, paredes laterales o borde exterior de la cabecera;
  - se dibuja desde donde está el vehículo de verdad, como lo vería un sensor que mira alrededor.
- **Una red de convolución pequeña** (3 capas, unos 47 000 parámetros) resume el mapa en 64 números, que entran al codificador junto a la observación. La dinámica latente, la recompensa, el valor y la política no cambian.
- **No hay pérdida nueva ni se reconstruye el mapa.** La consistencia latente ya obliga a predecir, en el espacio latente, el resumen de lo que se verá después de cada orden. Es el objetivo de JEPA, ahora sobre una entrada en la que hay algo que predecir.
- **Lo que sigue entrando en números:** la posición y el rumbo respecto a la salida, la velocidad, el volante, dónde queda el destino, la marcha y los 4 parámetros reales del vehículo.

| Variante | Qué recibe del viñedo | Opciones de `entrenar.py` |
|---|---|---|
| `num` (control) | los 3 números, como siempre | `--mu real` |
| `mapa` | el mapa local; los 3 números, tapados | `--mu real --mapa 32` |

**Biblioteca de entrenamiento nueva, la misma para las dos:** `joint_c6_obl_v1` (3 000 escenarios sorteados, semilla 30): saltos de 1 a 6 calles, como el experimento 23, y fin de calle oblicuo entre −35° y +35°, como el experimento 13. Con solo viñedos rectos el mapa sería otra manera de escribir los mismos 3 números. Las demostraciones del principio las dan las políticas `E_pert` y `E_pert_obl0` (estas ya practicaron el fin de calle oblicuo).

En esta biblioteca **los 3 números bastan** para describir el viñedo (el ángulo se deduce del destino). La variante `num` no juega con desventaja.

## Exámenes (se generan antes de entrenar; ninguno comparte escenarios con la biblioteca)

Todos salen de `dev_set_v2` (600 escenarios, que con `mj1` y `mj2` son 1 200 episodios) con `scripts/derivar_examen.py`, que vuelve a decidir con Hybrid A* qué maniobras son posibles y descarta los escenarios en los que el vehículo ya empieza chocando.

| Examen | Qué cambia | ¿Lo describen los 3 números? | ¿Visto al entrenar? |
|---|---|---|---|
| `dev_set_v2` | nada: fin de calle perpendicular | sí | sí |
| `dev_oblicuo_v1` | fin de calle oblicuo, sorteado entre −35° y +35° | sí (con el destino) | sí |
| `dev_paredes1_v1` | paredes laterales a 1 m de la maniobra en vez de a 2 m | **no** | **no** |
| `dev_cuna_v1` | cabecera en cuña: el borde exterior se desvía del fin de calle entre 7,5° y 15°, hacia un lado u otro; a media maniobra mide lo mismo | **no** | **no** |

- La cabecera en cuña es nueva en el simulador (`CropParams.borde_angle_deg`, `geometry.limite_cabecera`). Sin ella nada cambia.
- En `dev_paredes1_v1` y `dev_cuna_v1` la variante `num` recibe los mismos 3 números que en el viñedo normal: no tiene forma de saber que algo ha cambiado. La variante `mapa` lo tiene delante.

## Reglas (fijadas el 7 dic 2026, antes de lanzar)

- **Cómo se mide:** como en los experimentos 23–29. Política sola (`plan=0`), `mj1` y `mj2` juntas, maniobras posibles, escenario a escenario (McNemar exacto).
- **Qué modelo representa a cada variante:** su semilla mediana en maniobras completadas, sumando `dev_set_v2` y `dev_oblicuo_v1`. La misma semilla para todos los exámenes.
- **P1 · ¿El mapa puede sustituir a los 3 números? (decide)** `mapa` frente a `num` en `dev_set_v2` y en `dev_oblicuo_v1`, cada uno por separado. **Sustituye** si en los dos:
  - no completa menos con p < 0,05;
  - no queda más de 2 puntos por debajo;
  - no choca más con p < 0,05.
- **P2 · ¿Aguanta mejor formas que los números no describen y que nadie ha visto?** `mapa` frente a `num` en `dev_paredes1_v1` y en `dev_cuna_v1`, cada uno por separado, con el criterio de siempre:
  - **supera:** al menos 1,5 puntos más con p < 0,05 y sin chocar más con p < 0,05;
  - **no llega:** completa menos con p < 0,05;
  - **empata:** lo demás.
  
  No hay pronóstico: ninguno de los dos ha practicado con paredes o bordes en otro sitio. Se cuenta además, como descripción, contra qué choca cada uno.
- **P3 · Referencias (descripción, no deciden):**
  - `num` frente a `lat4_pi` (semilla 0) en `dev_set_v2`: cuánto cuesta entrenar con más formas;
  - `lat4_pi` en los tres exámenes nuevos: qué hace un modelo que solo vio viñedos rectos;
  - `octava` (el modelo adoptado) en `dev_oblicuo_v1` y `dev_paredes1_v1`. En la cuña no: su simulador escrito a mano no la conoce.
- **P4 · Conjuntos (descripción):** los 3 modelos de cada variante juntos, como en el experimento 27 (`nn10` y `gg10`: `im=10`, `elige=min`, sin regla de parada), con los mismos criterios de P1 y P2.
- **Qué se decide:**
  - si P1 sale, el mapa pasa a ser la entrada del viñedo en el siguiente modelo del mundo (junto con la memoria del experimento 29, si esa también sale);
  - P2 dice si además se puede afirmar que generaliza a formas nuevas. Si no sale, el paso siguiente sería entrenar con más variedad de formas, en otro experimento.
- **No se adopta ningún modelo:** las dos variantes reciben el vehículo real, que en un vehículo de verdad no se tiene. Por eso no hay examen de confirmación y `eval_set_v9` no se toca. Los tres exámenes derivados se usan una sola vez y no se ajusta nada con ellos.
- **No hay más rondas.**

## Cautelas (escritas antes de lanzar)

- **El mapa es ideal:** sin zonas tapadas, sin ruido y dibujado desde la posición real. Un sensor de verdad no ve detrás de las filas.
- **Con ruido de sensores (`mj1s`) la comparación no es pareja:** el mapa enseña dónde están las filas de verdad aunque la posición medida tenga error; los números no. Se da aparte y no decide.
- **Resolución de 0,5 m:** las filas miden 0,5 m y la holgura en la calle es de centímetros. Lo fino sigue viniendo de la posición y del destino, que entran en números.
- **Ventana de 16 m:** en saltos largos la calle de destino no se ve al empezar.
- **El fondo del cultivo no está en el mapa:** el simulador corta a 5 m dentro de la calle, pero ahí no hay nada físico.
- **La posición respecto a la salida y el destino siguen llegando en números.** Este experimento solo sustituye la descripción del viñedo.
- **El vehículo es el real** en las dos variantes, para medir solo el viñedo.
- **El modelo con mapa hace menos actualizaciones en el mismo tiempo:** la red de convolución cuesta. Se dan las actualizaciones y los pasos de cada variante junto a cada resultado (ver la prueba de funcionamiento).
- **Solo MuJoCo** y una sola familia de terrenos, como desde el experimento 21.
- **Dos formas nuevas, no todas:** paredes más cerca y cabecera en cuña. Filas curvas, huecos u obstáculos sueltos quedan fuera.
- **Coste:** una biblioteca, tres exámenes derivados y 6 entrenamientos de 5,3 horas.

## Estado (8 dic 2026): terminado (resultado al final)

- **Datos, hechos el 7 dic:**
  - biblioteca `joint_c6_obl_v1`: 2 946 escenarios con maniobra de 3 000 sorteados (56 minutos);
  - `dev_oblicuo_v1`: 594 escenarios, 552 posibles (6 descartados por empezar chocando);
  - `dev_paredes1_v1`: 574 escenarios, 461 posibles (26 descartados; con las paredes a 2 m eran posibles 517);
  - `dev_cuna_v1`: 600 escenarios, 543 posibles (con la cabecera normal, 537).
- **La primera prueba de funcionamiento falló (7 dic) y no arrancó nada,** como estaba previsto. Falló una comprobación de juguete mal planteada, no el modelo:
  - le daba 800 actualizaciones para aprender una recompensa que solo se ve en el mapa, y con los ritmos de aprendizaje de serie hacen falta unas 4 000;
  - medido el 8 dic: con 4 000 actualizaciones, o con 800 y un ritmo 10 veces mayor, la aprende entera (correlación 0,999), y el nivel se lee del latente con una recta (R² de 0,41 a 1,00);
  - la comprobación usa ahora el ritmo 10 veces mayor.
- **Segunda prueba (8 dic), `12446672`: funciona todo.**
  - las 37 comprobaciones pasan;
  - los dos entrenamientos de 12 minutos y los dos exámenes pequeños (política sola y conjunto) acaban bien;
  - con 12 minutos de entrenamiento el modelo con mapa ya completa el 20–27 % de las maniobras de `dev_set_v2` (`mj1`);
  - memoria usada: 6,3 GB (se piden 48 GB porque al llenarse la memoria de transiciones los mapas ocupan otros 6 GB);
  - el trabajo quedó marcado como fallido por su última orden, que solo imprimía un resumen, y eso canceló la cadena. Ya corregida en `lat30_prueba.txt`.
- **Velocidad, medida en la prueba** (10 minutos, mismos núcleos):

  | Variante | Actualizaciones | Pasos recogidos |
  |---|---|---|
  | `num` | 17 495 | 271 869 |
  | `mapa` | 10 548 | 272 288 |

  **El modelo con mapa hace el 60 % de las actualizaciones** en el mismo tiempo (la red de convolución cuesta) y recoge los mismos datos. La comparación sigue siendo a igual tiempo, como estaba fijado: es una desventaja para `mapa` y se dará junto a cada resultado.
- **Lanzados el 8 dic,** tras revisar la prueba: entrenamientos `12446920_[0-5]` y exámenes `12446921_[0-12]`.
- **El código nuevo está en una copia aparte en el CESGA** (`$STORE/HeadlandRL/tmp30`), para no cambiar los ficheros que usa el experimento 29. Cuando acaben los dos, se sincroniza la carpeta principal y se borra la copia.

## Uso

```bash
# datos: biblioteca y exámenes derivados
sbatch --time=04:00:00 --job-name=lat30b --export=ALL,MODE=joint,N=3000,SEMILLA=30,CALLES=6,ANGULO=35,NOMBRE=joint_c6_obl_v1 cluster/library.sbatch
sbatch --job-name=lat30d --array=0-2 --export=ALL,TAREAS=cluster/tareas/lat30_datos.txt cluster/lote.sbatch
# prueba de funcionamiento
sbatch --job-name=lat30p --mem=48G --array=0 --export=ALL,TAREAS=cluster/tareas/lat30_prueba.txt cluster/lote.sbatch
# entrenamientos (6) y exámenes (13 tareas)
J=$(sbatch --parsable --job-name=lat30 --mem=48G --array=0-5 --export=ALL,TAREAS=cluster/tareas/lat30_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=lat30e --array=0-12 --export=ALL,TAREAS=cluster/tareas/lat30_dev.txt cluster/lote.sbatch
```

Resultados en `runs/latente30/{num,mapa}/seed_<n>/` y `runs/conjunto30/<modelo>/<condición>/exam_<examen>/`.

## Resultado (8 dic 2026)

**En una línea:** el mapa sustituye a los 3 números del viñedo, y con ventaja, en las formas que ha practicado y en la cabecera en cuña; pero **con las paredes más cerca se viene abajo** (completa el 1 %). Ver el viñedo no basta para aguantar cualquier forma nueva.

Los 6 entrenamientos y los 13 exámenes acabaron bien. `mj1` y `mj2` juntas; maniobras completadas y, entre paréntesis, choques:

| Modelo | `dev_set_v2` (recto) | `dev_oblicuo_v1` | `dev_paredes1_v1` | `dev_cuna_v1` | Actualizaciones (miles) |
|---|---|---|---|---|---|
| `num` (3 números), semilla 0 | 81,8 (17,6) % | 76,7 (16,9) % | 34,4 (67,2) % | 78,9 (20,5) % | 572 |
| `num`, semilla 1 | 73,2 (8,7) % | 70,5 (7,9) % | 43,5 (52,6) % | 68,2 (15,2) % | 479 |
| **`num`, semilla 2 (mediana)** | **72,9 (17,3) %** | **70,9 (15,2) %** | **51,6 (47,4) %** | **68,9 (22,4) %** | 544 |
| `mapa`, semilla 0 | 89,5 (8,1) % | 87,2 (10,1) % | 6,0 (61,6) % | 87,9 (9,1) % | 332 |
| `mapa`, semilla 1 | 74,7 (21,4) % | 73,1 (20,9) % | 3,7 (62,3) % | 71,5 (23,9) % | 231 |
| **`mapa`, semilla 2 (mediana)** | **87,5 (7,4) %** | **83,4 (8,5) %** | **1,3 (40,3) %** | **86,1 (7,3) %** | 314 |
| `nn10` (3 con números) | 88,5 (6,4) % | 86,5 (7,1) % | 37,5 (64,9) % | 83,2 (13,5) % | |
| `gg10` (3 con mapa) | 90,8 (7,7) % | 89,9 (7,9) % | 3,9 (49,8) % | 89,5 (7,8) % | |
| `lat4_pi` semilla 0 (solo vio viñedos rectos) | 89,1 (6,2) % | 36,6 (32,3) % | 60,3 (47,6) % | 84,3 (12,8) % | |
| `octava` | 81,2 (8,6) % | 75,7 (8,8) % | 64,4 (7,7) % | no se puede | |

Todos recogieron entre 5,4 y 6,1 millones de pasos en 5,2 horas. El modelo con mapa hizo el 58 % de las actualizaciones del de números, como en la prueba.

- **Semilla mediana** (sumando `dev_set_v2` y `dev_oblicuo_v1`): la 2 en las dos variantes (`num`: 1 726 / 1 564 / 1 566 maniobras; `mapa`: 1 924 / 1 609 / 1 861).
- **P1 · ¿El mapa puede sustituir a los 3 números? Sí, y además supera.**
  - `dev_set_v2`: 87,5 % frente a 72,9 % (+14,6 puntos; 202 escenarios a favor y 45 en contra, p < 0,0001) y choca menos (7,4 % frente a 17,3 %, p < 0,0001);
  - `dev_oblicuo_v1`: 83,4 % frente a 70,9 % (+12,5; 198 / 60, p < 0,0001) y choca menos (8,5 % frente a 15,2 %, p < 0,0001).
- **P2 · ¿Aguanta mejor formas que nadie ha visto? Una sí y otra no.**
  - **Cabecera en cuña: supera.** 86,1 % frente a 68,9 % (+17,2; 230 / 43, p < 0,0001) y choca menos (7,3 % frente a 22,4 %). `num` choca 72 veces contra el borde exterior, que no ve; `mapa`, 8.
  - **Paredes a 1 m: no llega.** 1,3 % frente a 51,6 % (8 / 472, p < 0,0001). Las tres semillas con mapa quedan entre el 1 y el 6 %.
  - **Qué le pasa con las paredes cerca** (maniobras posibles, semilla mediana): casi no choca con las paredes (28 veces; `num`, 286; `lat4_pi`, 346), así que las ve. Pero en el 57 % agota el tiempo: conduce 22 m de mediana, hace 8 tramos y se queda a 1,1 m de la meta sin entrar. En otro 38 % acaba chocando con una fila. Nunca había visto una pared tan cerca de la calle de destino y no sabe terminar la maniobra.
- **P3 · Referencias (descripción):**
  - **Entrenar con más formas le cuesta mucho al modelo con números:** `num` completa 16,2 puntos menos que `lat4_pi` en los viñedos rectos (72,9 % frente a 89,1 %; 38 / 212) y choca más (17,3 % frente a 6,2 %).
  - **Al modelo con mapa no le cuesta:** 87,5 % frente a 89,1 % de `lat4_pi` (48 / 65, p = 0,13), y además sabe los oblicuos.
  - `lat4_pi`, que solo vio viñedos rectos: 36,6 % en oblicuos, 60,3 % con las paredes cerca y 84,3 % en la cuña.
  - `octava`: 75,7 % en oblicuos y 64,4 % con las paredes cerca, chocando poco (8,8 y 7,7 %). En oblicuos `mapa` la supera (+7,7; 161 / 76, p < 0,0001, mismos choques).
- **P4 · Conjuntos (descripción):** `gg10` frente a `nn10`, mismo dibujo con menos distancia.
  - recto: 90,8 % frente a 88,5 % (+2,2; 49 / 25, p = 0,007), choques 7,7 % frente a 6,4 % (p = 0,10): sustituye;
  - oblicuo: 89,9 % frente a 86,5 % (+3,4; 74 / 37, p = 0,0006): sustituye;
  - cuña: 89,5 % frente a 83,2 % (+6,3; 91 / 23), choques 7,8 % frente a 13,5 %: supera;
  - paredes a 1 m: 3,9 % frente a 37,5 %: no llega.
  - En los viñedos rectos `gg10` queda como `lat4_pi` (90,8 % frente a 89,1 %, p = 0,06) y 9,6 puntos por encima de `octava`.
- **Con ruido de sensores (`mj1s`, no decide):** `mapa` 89,2 % (5,5 %) y `num` 78,8 % (15,0 %); `gg10` 93,1 % y `nn10` 90,1 %. Aquí el mapa es ideal, como avisaba la cautela.
- **Tiempo por decisión** (política sola): 0,4 ms con números y 1,5 ms con mapa.

**Lo que hay que leer con cuidado:**
- **Las semillas se dispersan mucho.** `num` va del 73 al 82 % y `mapa` del 75 al 90 %. Semilla a semilla el mapa gana en 2 de 3; en la semilla 1 completa parecido (+1,5 puntos) pero choca mucho más (21,4 % frente a 8,7 %).
- **La semilla 1 del mapa fue la que menos aprendió:** 231 000 actualizaciones frente a 314 000–332 000 de las otras dos; le tocó un nodo más lento.
- **La ventaja del mapa sobre los números es en parte debilidad de los números:** con el fin de calle oblicuo en el entrenamiento, el modelo con números baja 16 puntos en lo que ya sabía.

**Conclusión, con las reglas fijadas:**
- **P1 sale:** el mapa pasa a ser la entrada del viñedo en el siguiente modelo del mundo.
- **P2 no permite decir que generaliza a formas nuevas.** Aguanta la cuña y no las paredes cerca. Como estaba previsto, el paso siguiente sería entrenar con más variedad de formas (por ejemplo, paredes a distancias sorteadas), en otro experimento.
- **No se adopta ningún modelo** y no hay más rondas. Los tres exámenes derivados quedan usados.
- Siguen en pie las cautelas: mapa ideal, vehículo real y solo MuJoCo.

