# Experimento 36 · Examen final para el paper

**Para qué.** Las cifras del paper salen hoy de exámenes distintos:

- unas de `eval_set_v8` a `v11`, cada uno usado para confirmar una sola cosa;
- otras de `dev_set_v2`, que está muy usado;
- y la comparación en el simulador propio solo se ha medido en desarrollo.

Este experimento examina **una sola vez**, en un examen que nadie ha tocado (`eval_set_v12`), a todos los sistemas del trabajo en las mismas condiciones. De ahí sale la tabla principal del paper.

**De dónde sale.** Pedido el 9 dic 2026 con "Sí", en respuesta a "¿Preparo el examen final en `eval_set_v12` antes de que empieces el paper?". No se entrena nada.

## Qué se examina (fijado el 9 dic 2026, antes de lanzar)

**El examen:** `eval_set_v12`, semilla 2039: 1 200 escenarios, de los que 1 070 son maniobras posibles. Se construyó en el experimento 34 y no se ha usado: el 34 y el 35 acabaron sin candidato.

**Los sistemas:**

| Nombre | Qué es | De dónde |
|---|---|---|
| `clasico` | Hybrid A* y un seguidor de camino, sin nada aprendido | línea base |
| `fpert` | una sola política aprendida (el alumno de F_pert), sin planificador | pasos B–F |
| `octava` | planificador que elige entre políticas aprendidas, con filtro de partículas: el modelo adoptado | experimentos 10–13 |
| `cp10_v4a` | conjunto de 3 modelos del mundo que imaginan y vetan, con filtro de partículas | experimento 27 |
| `ss10_r` | conjunto de 3 modelos del mundo con memoria, entrenados con ruido, y la regla de parar por aviso de choque | experimentos 31 y 33 |
| `sr_ss10` | el mismo sin regla de parar | para medir lo que hace la regla |

**Las condiciones:** 11. Las cuatro primeras, en el simulador propio; las demás, en MuJoCo.

| Grupo | Condiciones |
|---|---|
| Simulador propio (donde se desarrolló `octava`) | `base`, `sensores` (ruido), `reservada` (actuadores con fallos), `ambas` |
| MuJoCo, terreno de campo (donde se entrenaron los modelos del mundo) | `mj1`, `mj2` (difícil), `mj1s` (ruido) |
| MuJoCo, físicas que ningún modelo ha visto (experimentos 34 y 35) | `mjr` (actuadores), `mjb` (barro), `mjl` (ladera), `mjlr` (ladera y actuadores) |

**Todo va a `runs/final36/<sistema>/<condición>/exam_eval_set_v12/`.** Las tablas las saca `analizar.py`, escrito y probado antes de lanzar con los resultados de desarrollo.

## Reglas (fijadas el 9 dic 2026, antes de lanzar)

- **Criterios de siempre**, escenario a escenario (McNemar exacto):
  - **supera:** completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05;
  - **no llega:** completa menos con p < 0,05;
  - **sustituye:** no "no llega", no queda más de 2 puntos por debajo y no choca más con p < 0,05;
  - **no sustituye:** el resto (por ejemplo, empata en maniobras y choca más).
- **Bloques:**

  | Bloque | Condiciones |
  |---|---|
  | propio sin ruido | `base` + `reservada` |
  | propio con ruido | `sensores` + `ambas` |
  | campo sin ruido | `mj1` + `mj2` |
  | campo con ruido | `mj1s` |
  | actuadores, barro, ladera, ladera + actuadores | cada una por separado |

- **Las afirmaciones del paper y lo que predigo,** escrito con lo visto en desarrollo:

  | Afirmación | Comparación | Bloques | Predicción |
  |---|---|---|---|
  | **A1** | `ss10_r` frente a `octava` | campo | supera sin ruido; sustituye con ruido |
  | **A2** | `ss10_r` frente a `octava` | las cuatro físicas no vistas | supera en las cuatro |
  | **A3** | `ss10_r` frente a `octava` | simulador propio | no sustituye en ninguno de los dos: empata en maniobras y choca más |
  | **A4** | `ss10_r` frente a `cp10_v4a` | campo | sustituye en los dos (la memoria hace lo mismo que el filtro de partículas) |
  | **A5** | `octava` frente a `clasico` | todos | supera en todos |
  | **A6** | `ss10_r` frente a `clasico` | todos | supera en todos |

- **Se informa además, sin veredicto:**
  - `fpert` en todas las condiciones;
  - la regla de parar (`ss10_r` frente a `sr_ss10`): cuánto cuesta en maniobras posibles y cuántos choques quita en las imposibles, en cada bloque;
  - intervalos de confianza al 95 % (Wilson) de cada cifra (`tabla.csv`).
- **El examen se usa una vez.** No se repite, no se cambia ningún sistema y no se quita ninguna condición después de ver los resultados.
- **Si una afirmación no se cumple,** el paper la presenta como no confirmada, con las cifras de este examen.
- **Si un examen falla por algo técnico** (el almacenamiento del CESGA, por ejemplo), se relanza igual. Eso se dice en el estado.
- **Adoptar:** este examen no cambia por sí solo el modelo adoptado (`octava`). Qué sistema es "la propuesta" del paper depende del criterio de seguridad, pendiente con los directores (A3 y la regla de parar).

## Cautelas (escritas antes de lanzar)

- **Son muchas comparaciones.** Las seis afirmaciones están escritas antes; el resto es descriptivo y no se le aplica corrección por comparaciones múltiples.
- **Las predicciones salen de lo visto en desarrollo,** con estos mismos sistemas. Este examen confirma o no lo ya visto; no descubre nada nuevo.
- **Las físicas no vistas las he definido yo,** y la regla de parar se eligió en campo. La ladera ya se ha mirado mucho en desarrollo (experimentos 34 y 35).
- **Los modelos del mundo se entrenaron solo en MuJoCo;** `octava` se desarrolló en el simulador propio. Cada uno juega en casa en un grupo.
- **Un solo conjunto de cada sistema,** sin repetir el entrenamiento con otras semillas: la variación entre entrenamientos no se mide aquí.
- **Todo es simulación** y el ruido es blanco.

## Resultado (10 dic 2026)

Los 34 trabajos (`12482322`) terminaron sin fallos. Las tablas completas, con los p-valores, están en `resultado.md`; las cifras con intervalos al 95 %, en `tabla.csv`.

**Las seis afirmaciones se cumplen.** La A1 sale incluso mejor de lo predicho: con ruido, el modelo del mundo supera a la octava ronda en vez de solo sustituirla.

| Afirmación | Bloques | Resultado |
|---|---|---|
| **A1** `ss10_r` frente a `octava`, campo | sin ruido | **supera**: 90,1 frente a 81,2 % (p < 10⁻³⁰); choca en 4,0 frente a 9,3 % de escenarios |
| | con ruido | **supera** (se predijo "sustituye"): 94,4 frente a 92,4 % (p = 0,015); choques 2,1 frente a 2,2 % |
| **A2** `ss10_r` frente a `octava`, físicas no vistas | actuadores | **supera**: 92,9 frente a 86,9 %; choques 1,8 frente a 7,7 % |
| | barro | **supera**: 93,4 frente a 79,9 %; choques 2,2 frente a 9,6 % |
| | ladera | **supera**: 82,6 frente a 69,1 %; choques 6,7 frente a 18,5 % |
| | ladera + actuadores | **supera**: 78,7 frente a 67,1 %; choques 7,7 frente a 20,2 % |
| **A3** `ss10_r` frente a `octava`, simulador propio | sin ruido | **no sustituye**: 91,1 frente a 91,5 % (p = 0,53), pero choca más: 2,1 frente a 1,2 % (p = 0,015) |
| | con ruido | **no sustituye**: 91,2 frente a 91,5 % (p = 0,57); choques 2,8 frente a 1,6 % (p = 0,001) |
| **A4** `ss10_r` frente a `cp10_v4a`, campo | sin ruido | **sustituye**: 90,1 frente a 90,0 %; choca menos: 4,0 frente a 6,9 % (p < 10⁻⁷) |
| | con ruido | **sustituye**: 94,4 frente a 93,0 % (p = 0,07); choca menos: 2,1 frente a 4,0 % (p = 0,003) |
| **A5** `octava` frente a `clasico` | los ocho | **supera** en todos, por 24 a 48 puntos |
| **A6** `ss10_r` frente a `clasico` | los ocho | **supera** en todos, por 36 a 49 puntos |

**Maniobras posibles completadas, por condición** (% de escenarios con choque entre paréntesis):

| Condición | clásico | política sola | octava | `cp10_v4a` | `ss10_r` | `sr_ss10` |
|---|---|---|---|---|---|---|
| propio | 45,3 (47,5) | 64,6 (37,5) | 92,5 (0,3) | 91,2 (3,0) | 93,2 (1,5) | 94,8 (4,2) |
| propio + ruido | 45,8 (46,4) | 65,6 (37,2) | 92,2 (1,0) | 92,0 (3,8) | 92,6 (2,0) | 94,6 (4,8) |
| propio + actuadores | 41,9 (48,7) | 60,5 (41,0) | 90,5 (2,1) | 88,7 (5,1) | 89,0 (2,8) | 91,3 (5,2) |
| propio + ruido + actuadores | 40,3 (49,9) | 60,8 (40,4) | 90,8 (2,2) | 89,0 (5,4) | 89,7 (3,7) | 91,8 (6,4) |
| MuJoCo campo | 47,8 (45,8) | 61,6 (39,8) | 89,6 (4,5) | 93,3 (3,8) | 94,2 (1,5) | 96,4 (4,1) |
| MuJoCo campo difícil | 45,3 (45,8) | 56,5 (43,5) | 72,8 (14,2) | 86,7 (10,0) | 86,0 (6,6) | 89,1 (10,0) |
| MuJoCo campo + ruido | 45,6 (46,7) | 63,8 (38,2) | 92,4 (2,2) | 93,0 (4,0) | 94,4 (2,1) | 96,2 (5,0) |
| actuadores (nueva) | 46,4 (47,7) | 57,0 (43,2) | 86,9 (7,7) | 90,6 (6,4) | 92,9 (1,8) | 95,1 (4,6) |
| barro (nueva) | 49,1 (45,2) | 62,2 (39,2) | 79,9 (9,6) | 92,1 (6,2) | 93,4 (2,2) | 95,9 (5,3) |
| ladera (nueva) | 43,6 (49,5) | 54,3 (46,3) | 69,1 (18,5) | 85,0 (13,0) | 82,6 (6,7) | 90,5 (10,6) |
| ladera + actuadores (nueva) | 42,7 (50,0) | 51,6 (47,8) | 67,1 (20,2) | 82,2 (15,3) | 78,7 (7,7) | 88,5 (11,5) |

**Descriptivo, sin veredicto:**

- **La política sola** (`fpert`) completa del 52 al 66 % y choca en casi todas las maniobras imposibles: no sabe parar.
- **El clásico** completa del 40 al 49 %, como en desarrollo (51 % en campo).
- **La regla de parar** (`ss10_r` frente a `sr_ss10`):
  - en campo, el simulador propio, actuadores y barro, cuesta de 1,8 a 2,6 puntos de maniobras posibles y baja los choques en las imposibles de 26–36 % a 7–11 %;
  - en ladera cuesta mucho más, de 8 a 10 puntos, como ya se vio en los experimentos 34 y 35.

## Conclusión

- **La tabla principal del paper sale de aquí,** y cuadra con todo lo visto en desarrollo.
- **El modelo del mundo con memoria y regla de parar (`ss10_r`):**
  - en MuJoCo es el mejor sistema en campo y en las cuatro físicas que no ha visto: completa más y choca menos que la octava ronda;
  - en el simulador propio, donde se desarrolló la octava, empata en maniobras pero choca algo más (2,1 frente a 1,2 % sin ruido).
- **Qué sistema es "la propuesta" del paper** sigue pendiente con los directores, porque depende del criterio de seguridad. Este examen da las cifras para decidirlo.
- **La ladera es la limitación honesta:** ahí la regla de parar pierde muchas maniobras posibles.

## Estado (10 dic 2026): terminado

- Lanzado el 10 dic a las 00:18 (pedido con "Sí, lánzalo"): `12482322_[0-33]`, los 34 completados sin relanzar nada.
- **`eval_set_v12` está usado.** El siguiente examen sin usar sería `eval_set_v13`, que no está construido.

## Uso

```bash
python experiments/36_examen_final/tareas.py
sbatch --job-name=lat36p --time=01:00:00 --export=ALL,TAREAS=cluster/tareas/lat36_prueba.txt cluster/lote.sbatch
sbatch --job-name=lat36 --array=0-33 --export=ALL,TAREAS=cluster/tareas/lat36_final.txt cluster/lote.sbatch
python experiments/36_examen_final/analizar.py      # tabla.csv y resultado.md en esta carpeta
```
