# Experimento 32 · Entrenar el modelo del mundo sin el camino guía de Hybrid A*

**Pregunta:** el modelo del mundo se entrena apoyado en un planificador clásico (Hybrid A*): cada escenario de entrenamiento lleva su camino guía. Si se le quita ese apoyo y solo se le premia por llegar a la meta, ¿aprende a conducir igual?

**De dónde sale.** Vía 3 del análisis del 7 de diciembre de 2026 (qué queda escrito a mano en el modelo del mundo), pedida el 8 de diciembre con "Mientras tanto, prepara la vía 3". Es la vía con más riesgo: el primer modelo del mundo (experimento 4) no aprendió sin guía, aunque entonces tampoco tenía un valor aprendido.

## Dónde entra hoy Hybrid A* en el entrenamiento

| Pieza | Qué hace hoy | Qué se pone en su lugar |
|---|---|---|
| **El premio** | 3 puntos por cada metro avanzado a lo largo del camino guía | 3 puntos por cada metro que se acerca a la meta en línea recta |
| **Las salidas a mitad de maniobra** | la mitad de los episodios empieza en un punto al azar del camino guía, para ver pronto cómo se acaba una maniobra | esa mitad empieza donde acaba el vehículo tras conducirlo al azar desde la meta |
| **Las demostraciones** | 3 de los 24 conductores empiezan con 60 000 pasos de políticas PPO, que se entrenaron con el camino guía | nada: todos los conductores exploran desde el principio |
| **La lista de escenarios** | solo hay escenarios en los que Hybrid A* encontró maniobra | **no se cambia** (ver cautelas) |

Lo demás del premio no viene del planificador y no se toca: 100 puntos por llegar, 10 por entrar en la zona de la meta, −10 por chocar, −0,1 por paso y −2 por cambio de marcha.

- **El premio nuevo no dice por dónde ir.** Lo que suma a lo largo de una maniobra solo depende de dónde empieza y dónde acaba, no del recorrido. Da pistas para explorar, pero penaliza de momento los tramos en que hay que alejarse de la meta.
- **Las salidas nuevas** (`salida_desde_meta` en `experiments/21_latente/entrenar.py`): se coloca el vehículo en la meta y se conduce al azar en el mismo simulador, de 1 a 5 tramos de 3 a 12 segundos. El primer tramo es marcha atrás, porque a la meta se llega de frente. Si una orden acaba en choque, se deshace y se sortea otro volante. No usa planificador ni ecuaciones del vehículo.

## Qué se sabe antes de empezar

- **La referencia ya existe:** `lat4_pi` (experimento 23), entrenado con las tres piezas. En `dev_set_v2`, `mj1` y `mj2` juntas: 89,1 / 86,1 / 89,1 % de maniobras completadas en sus 3 semillas (choca en 6,2 / 8,2 / 10,3 %).
- **Las salidas nuevas cubren sobre todo el final de la maniobra.** Medido el 8 dic en el portátil, con la física sencilla y la biblioteca `joint_v1` (200 salidas de cada tipo; `salidas.py`):

  | Salidas | Distancia a la meta (p10 / mediana / p90) | Error de rumbo respecto a la meta | Dentro de una calle |
  |---|---|---|---|
  | camino guía | 1,4 / 4,3 / 8,2 m | 22 / 90 / 168° | 2 % |
  | desde la meta | 1,0 / 2,8 / 5,9 m | 3 / 13 / 41° | 14 % |

  El 5 % de los intentos no se aleja de la meta y ese episodio sale de la salida real. El principio de la maniobra lo tiene que cubrir el modelo explorando desde la salida real.
- **Cuánto pesan las demostraciones no se ha medido nunca.**

## Qué se construye (fijado el 8 dic 2026, antes de lanzar)

Lo mismo que `lat4_pi` (modelo pequeño, segunda tanda, biblioteca `joint_c6_v1`, vehículo real, 3 semillas, 5,3 horas, modelo del final), quitando las piezas una detrás de otra:

| Variante | Premio | Salidas a mitad de maniobra | Demostraciones |
|---|---|---|---|
| `lat4_pi` (referencia, ya entrenado) | camino guía | camino guía | sí |
| `premio` | **acercarse a la meta** | camino guía | sí |
| `salidas` | acercarse a la meta | **desde la meta** | sí |
| `nada` | acercarse a la meta | desde la meta | **no** |

`nada` no usa Hybrid A* para aprender, salvo en la lista de escenarios. Los dos pasos intermedios sirven para saber qué pieza cuesta, si alguna cuesta.

- **En el código:** `configs/train_lat_mj_c6e.yaml` (el premio), `entrenar.py --salidas meta` y `--demo 0`. Sin esas opciones todo se comporta como antes.
- **Al examinar no cambia nada:** el examen no usa el premio ni las salidas a mitad de maniobra.

## Reglas (fijadas el 8 dic 2026, antes de lanzar)

- **Cómo se mide:** como en los experimentos 23–30. `dev_set_v2`, política sola (`plan=0`), `mj1` y `mj2` juntas (1 074 maniobras posibles), escenario a escenario (McNemar exacto).
- **Qué modelo representa a cada variante:** su semilla mediana en maniobras completadas. Se dan las tres. La referencia es `lat4_pi` semilla 0, como en los experimentos 29 y 30.
- **P1 · ¿Se puede entrenar sin el camino guía? (decide)** `nada` frente a `lat4_pi`. **Sí** si "sustituye": no completa menos con p < 0,05, no queda más de 2 puntos por debajo y no choca más con p < 0,05.
- **P2 · ¿Qué pieza cuesta?** Cada paso frente al anterior (`premio` frente a `lat4_pi`, `salidas` frente a `premio`, `nada` frente a `salidas`), con el criterio de siempre:
  - **supera:** al menos 1,5 puntos más con p < 0,05 y sin chocar más con p < 0,05;
  - **no llega:** completa menos con p < 0,05;
  - **empata:** lo demás.
- **Se da además, como descripción:**
  - cómo son las maniobras que completa cada variante: tramos, tiempo y distancia a las filas (el camino guía favorecía maniobras de pocos tramos);
  - choques en las maniobras posibles y en las imposibles;
  - `mj0` y `mj1s`, el desglose por tipo de escenario y las curvas de entrenamiento con sus actualizaciones y pasos.
- **Qué se decide:**
  - si P1 sale, los modelos del mundo siguientes se entrenan sin camino guía, y el paso siguiente es quitar también el filtro de la lista de escenarios;
  - si no sale, P2 dice qué pieza hay que conservar o sustituir mejor. **No hay más tandas en este experimento.**
- **No se adopta ningún modelo:** las tres variantes reciben el vehículo real, que en un vehículo de verdad no se tiene. Por eso no hay examen de confirmación y `eval_set_v10` no se toca.
- **Pronóstico, escrito antes:** es la vía con más riesgo. Lo más probable es que `premio` pierda poco y que la caída, si la hay, venga de las salidas, porque las nuevas cubren menos.

## Cautelas (escritas antes de lanzar)

- **La lista de escenarios sigue filtrada por Hybrid A*:** solo se entrena con viñedos y vehículos en los que el planificador encontró maniobra, y la pose de salida es la de la biblioteca. Quitar ese filtro mezcla esta pregunta con la del experimento 28 (entrenar viendo maniobras imposibles) y se deja para después.
- **El examen también usa Hybrid A*** para decir qué maniobras son posibles. Eso es medir, no entrenar.
- **El premio nuevo sigue estando escrito a mano,** pero solo dice dónde está la meta, que es la definición de la tarea.
- **Las salidas desde la meta tienen reglas elegidas a mano** (tramos largos, el primero marcha atrás). Las primeras versiones, con órdenes al azar sin más, no se alejaban ni 1,5 m de la meta. No usan el viñedo ni el vehículo.
- **Conducir desde la meta cuesta tiempo de simulador:** las variantes `salidas` y `nada` recogerán menos pasos en las mismas 5,3 horas. Se dan actualizaciones y pasos.
- **La referencia se entrenó el 1 de diciembre** con la misma receta; el código de entrenamiento ha cambiado desde entonces solo en opciones que aquí están apagadas (memoria, mapa).
- **La escalera no separa del todo las piezas:** cada paso se mide con las anteriores ya quitadas.
- **Solo MuJoCo** y una sola familia de terrenos, como desde el experimento 21.
- **Coste:** 9 entrenamientos de 5,3 horas con 32 núcleos y sus exámenes.

## Estado (9 dic 2026): terminado (resultado al final)

- Código, configuración, tareas y pruebas escritos. Las 2 pruebas nuevas (`tests/test_sin_guia.py`: el premio no mira el camino guía; las salidas desde la meta no empiezan chocando) pasan en el portátil.
- **Prueba de funcionamiento, `12450951`: funcionó entera** (41 minutos, 5,6 GB; el límite era 1 hora).
  - Pasan las 16 pruebas (14 del modelo latente y las 2 nuevas). Tardan 22 minutos en un nodo del CESGA: para otra prueba de funcionamiento, pedir más de 1 hora.
  - Salidas en MuJoCo con la biblioteca de entrenamiento (300 por tipo; p10 / mediana / p90). Camino guía: a 1,3 / 5,2 / 11,4 m de la meta, error de rumbo 18 / 91 / 159°, 2 % dentro de una calle. Desde la meta: 1,0 / 2,7 / 5,1 m, 2 / 12 / 38°, 20 % dentro de una calle; 10 de 300 intentos no se alejan de la meta; 0,54 s por intento. Coincide con la medida del portátil: las salidas desde la meta quedan más cerca y mejor orientadas que las del camino guía.
  - Entrenamientos cortos: `nada` 15 761 actualizaciones y 211 257 pasos en 12 minutos; `premio` 6 683 y 125 701 en 4 minutos. El 54 % de los episodios de `nada` sale de la salida real, como se esperaba (la mitad, más los intentos fallidos desde la meta).
  - El examen pequeño del modelo `nada` de 12 minutos funciona de principio a fin (completa entre el 18 y el 38 % según el régimen; es solo una comprobación de que todo encaja).
- **Lanzado el 8 dic** (pedido con "Sí, tras la prueba"): entrenamientos `12451078_[0-8]`, corriendo desde las 22:02 (acaban hacia las 3:20 del 9 dic), y exámenes `12451079_[0-8]`, encadenados a los entrenamientos. Comprobado en el arranque que cada variante usa lo suyo: `premio` salidas del camino guía y 3 conductores de demostración; `salidas` salidas desde la meta y 3 de demostración; `nada` salidas desde la meta y ninguno.
- **Cortados el 9 dic a las 00:39 y reanudados.** La cuenta del CESGA alcanzó su cuota de número de ficheros (300 000) y los nueve entrenamientos murieron a la vez, a las 2,6 horas de 5,3 (los exámenes se cancelaron solos). No es un fallo del modelo.
  - Último punto guardado: 00:32, a las 2,50 horas, con 254 000–268 000 actualizaciones y 2,6–3,1 millones de pasos.
  - Para liberar ficheros se empaquetaron los episodios de los entrenamientos ya terminados (experimentos 21 a 30) en un `datos.tar` por entrenamiento (`cluster/empaquetar_datos.sh`, trabajo `12452701`); no se borró información.
  - Reanudados desde ese punto por las 2,80 horas que faltaban (`cluster/tareas/lat32_reanudar.txt`, con `--demo 0` en todos: las demostraciones del principio ya estaban dadas y no se repiten): entrenamientos `12452706_[0-8]` y exámenes `12452707_[0-8]`.
  - **Cautela añadida:** los nueve entrenamientos tienen el mismo corte en medio. Se repiten los 7 minutos de aprendizaje entre el punto guardado y el corte, los conductores arrancan de nuevo y la cuenta de pasos deja fuera los recogidos en esos 7 minutos (en torno al 2 %). El tiempo total de aprendizaje sigue siendo 5,3 horas. La referencia `lat4_pi` no tuvo corte; entre los tres escalones la comparación sigue siendo pareja.
- **Terminados el 9 dic a las 03:46** (los nueve entrenamientos, 5,18 horas de aprendizaje cada uno) y examinados (`12452707_[0-8]`). Resultado, más abajo.
- **El código nuevo está en una copia aparte en el CESGA** (`$STORE/HeadlandRL/tmp32`), para no cambiar los ficheros que usa el experimento 31. Cuando acaben los dos, se sincroniza la carpeta principal y se borran las copias.

## Uso

```bash
# de dónde salen los episodios, con y sin camino guía (solo describe)
uv run python experiments/32_latente_sin_guia/salidas.py --n 300
# prueba de funcionamiento (unos 45 minutos)
sbatch --job-name=lat32p --time=01:00:00 --export=ALL,TAREAS=cluster/tareas/lat32_prueba.txt cluster/lote.sbatch
# entrenamientos y exámenes, encadenados
J=$(sbatch --parsable --job-name=lat32 --array=0-8 --export=ALL,TAREAS=cluster/tareas/lat32_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=lat32e --array=0-8 --export=ALL,TAREAS=cluster/tareas/lat32_dev.txt cluster/lote.sbatch
```

Los modelos quedan en `runs/latente32/<variante>/seed_<n>/` (exámenes: `lat10p_pi`, `lat10s_pi` y `lat10n_pi` en `runs/conjunto32/`).

## Resultado (9 dic 2026)

**En una línea:** no. Sin el camino guía el modelo aprende a conducir, pero peor y de forma menos fiable: el modelo sin nada del planificador completa 7 puntos menos que la referencia. La pieza que más cuesta es el premio, no las salidas (al revés del pronóstico).

`dev_set_v2`, política sola, maniobras completadas y, entre paréntesis, choques:

| Variante | `mj1` y `mj2` juntas, semillas 0 / 1 / 2 | Las 3 semillas juntas | Actualizaciones (miles) | Pasos (millones) |
|---|---|---|---|---|
| `lat4_pi` (referencia, con camino guía) | **89,1** / 86,1 / 89,1 % (6,2 / 8,2 / 10,3 %) | 88,1 % (8,3 %) | 532 / 542 / 557 | 5,9 / 6,0 / 6,2 |
| `premio` (`lat10p_pi`) | 70,2 / 86,5 / **75,0** % (8,9 / 11,8 / 15,6 %) | 77,2 % (12,1 %) | 468 / 540 / 542 | 5,8 / 6,1 / 6,1 |
| `salidas` (`lat10s_pi`) | 87,6 / **86,9** / 77,2 % (7,8 / 8,8 / 19,3 %) | 83,9 % (12,0 %) | 534 / 548 / 525 | 5,5 / 5,5 / 5,4 |
| `nada` (`lat10n_pi`) | 88,2 / 80,3 / **81,8** % (10,6 / 13,5 / 4,5 %) | 83,4 % (9,5 %) | 535 / 536 / 524 | 5,4 / 5,3 / 5,3 |
| `octava` | 81,2 % (8,6 %) | | | |

En negrita, la semilla mediana de cada variante, que es la que entra en las reglas.

- **P1 · ¿Se puede entrenar sin el camino guía? (decide) No.** `nada` frente a `lat4_pi`: 81,8 % frente a 89,1 % (−7,4 puntos; 53 escenarios a favor y 132 en contra, p < 0,0001). Choca menos (4,5 % frente a 6,2 %; 30 / 51, p = 0,03), pero porque se queda sin acabar: de sus 196 maniobras posibles sin completar, 161 son por agotar el tiempo.
- **P2 · ¿Qué pieza cuesta?**
  - **`premio` frente a `lat4_pi`: no llega.** 75,0 % frente a 89,1 % (−14,2 puntos; 34 / 186, p < 0,0001) y choca más del doble (15,6 % frente a 6,2 %; 144 / 32, p < 0,0001).
  - **`salidas` frente a `premio`: supera.** 86,9 % frente a 75,0 % (+11,9 puntos; 161 / 33, p < 0,0001) y choca menos (8,8 % frente a 15,6 %; 48 / 129, p < 0,0001).
  - **`nada` frente a `salidas`: no llega.** 81,8 % frente a 86,9 % (−5,1 puntos; 57 / 112, p < 0,0001), con menos choques (4,5 % frente a 8,8 %; 23 / 75, p < 0,0001).
- **Ninguna variante sustituye a la referencia.** La que más se acerca es `salidas`: 86,9 % frente a 89,1 % (−2,2 puntos; 44 / 68, p = 0,03) y más choques (8,8 % frente a 6,2 %; 56 / 25, p = 0,0008).
- **Lo que más pesa es la dispersión entre semillas.** Con camino guía las tres semillas quedan entre el 86 y el 89 %. Sin él, cada variante tiene al menos una semilla mala (70, 77 y 80 %) y alguna buena (86–88 %, casi como la referencia, aunque con más choques). Por eso las comparaciones entre escalones dependen mucho de qué semilla queda de mediana:
  - juntando las tres semillas, `premio` pierde 10,9 puntos frente a la referencia, `salidas` 4,2 y `nada` 4,7 (todas con p < 0,0001);
  - así mirado, `salidas` y `nada` quedan igual (83,9 % y 83,4 %; 265 / 249, p = 0,51): **no se puede decir que quitar las demostraciones cueste**, aunque la regla fijada, con las medianas, diga que no llega;
  - que las salidas desde la meta mejoren al escalón `premio` sí se ve de las dos formas (+11,9 puntos con las medianas, +6,7 juntando semillas).
- **El control durante el entrenamiento no lo avisaba.** En los últimos controles, sobre los escenarios de entrenamiento, las nueve repeticiones completaban el 84–91 % (la referencia, el 90–93 %). Las semillas malas solo se ven en el examen.
- **Dónde fallan las semillas malas:** en los escenarios más estrechos, y casi siempre por dar vueltas hasta agotar el tiempo. `nada` semilla 2 completa el 42,5 % de los escenarios nominales (la referencia, el 100 %) y el 49,0 % de los que están al límite; en los demás tipos queda cerca de la referencia. `premio` semilla 0 hace lo mismo (40,0 % y 42,7 %).
- **Por tipo de escenario** (medianas: `lat4_pi` / `premio` / `salidas` / `nada`):
  - nominal: 100,0 (0,0) / 82,5 (17,5) / 95,0 (0,0) / 42,5 (0,0) %;
  - dentro de distribución: 89,6 (5,8) / 65,8 (22,9) / 90,0 (5,8) / 81,2 (5,0) %;
  - geometría nueva: 97,9 (0,8) / 90,8 (5,0) / 98,3 (1,2) / 95,4 (0,8) %;
  - vehículo nuevo: 75,9 (13,3) / 67,0 (20,8) / 73,2 (17,9) / 79,5 (8,3) %;
  - los dos: 92,4 (2,1) / 78,8 (12,5) / 86,0 (10,0) / 90,7 (3,3) %;
  - al límite de lo posible: 84,4 (11,0) / 64,6 (16,5) / 81,2 (11,0) / 49,0 (6,0) %.
- **Cómo son las maniobras** (los 674 episodios que completan las cuatro medianas): `lat4_pi` 2,09 tramos y 21,6 s; `premio` 1,88 y 21,3 s; `salidas` 1,96 y 21,5 s; `nada` 2,28 y 23,0 s. La distancia mínima a las filas, 0,26–0,31 m en todas. Sin camino guía no salen maniobras de otro estilo; `nada` usa algo más de tramos y de tiempo.
- **Choques en posibles / imposibles** (medianas): `lat4_pi` 5,1 / 15,9 %; `premio` 15,6 / 15,1 %; `salidas` 8,2 / 14,3 %; `nada` 3,3 / 15,1 %.
- **Terreno firme y ruido de sensores** (`mj0` y `mj1s`, medianas frente a `lat4_pi`): lo mismo que arriba. `premio` −11,5 y −9,9 puntos; `salidas` −2,0 y −2,0 (sin diferencia significativa en completadas, pero choca más); `nada` −7,6 y −6,1.
- **Pasos recogidos:** `salidas` y `nada` recogen un 10 % menos que la referencia en el mismo tiempo, como se esperaba (conducir desde la meta cuesta simulador). Las actualizaciones son las mismas, salvo `premio` semilla 0 (468 000, un 13 % menos; es también su peor semilla).

**El pronóstico falló en la pieza.** Se esperaba que `premio` perdiera poco y que la caída viniera de las salidas. Ha sido al revés: quitar el premio del camino guía es lo que más cuesta, y las salidas desde la meta, que cubren menos, recuperan buena parte. Explicación probable, no comprobada: el premio por acercarse en línea recta castiga los tramos en que hay que alejarse de la meta, y ver muchos finales de maniobra fáciles (las salidas desde la meta quedan cerca y bien orientadas) lo compensa en parte.

**Qué se decide** (como estaba fijado):
- **Los modelos del mundo siguientes siguen entrenándose con el camino guía.** No se quita el filtro de la lista de escenarios.
- **La pieza que habría que sustituir mejor es el premio.** Las salidas desde la meta y entrenar sin demostraciones no quedan descartadas, pero no están probadas por separado (la escalera las mide con el premio ya cambiado).
- **No hay más tandas en este experimento** y no se adopta ningún modelo. `eval_set_v10` no se ha tocado aquí.

Cautelas que siguen en pie: una sola semilla mediana por variante con mucha dispersión; los nueve entrenamientos tuvieron el mismo corte en medio y la referencia no; solo MuJoCo.
