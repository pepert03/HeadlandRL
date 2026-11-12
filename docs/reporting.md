# HeadlandRL: informe de seguimiento

Este documento explica el proyecto a alguien que no lo conoce y recoge, en orden, lo que se va haciendo, por qué y con qué resultado. Se actualiza a medida que avanza el trabajo.

**Última actualización:** 12 de noviembre de 2026

---

## Resumen

| | |
|---|---|
| **Objetivo** | Que un vehículo agrícola aprenda por sí solo a cambiar de calle en un viñedo, y estudiar cómo hacer que eso funcione en viñedos y vehículos distintos de los vistos durante el entrenamiento. |
| **Vehículo de referencia** | El Renault Twizy que el Centro de Automática y Robótica (CSIC-UPM) automatizó para inspeccionar viñedos. |
| **Dónde estamos** | **Pasos A–F** entrenados y examinados (10 repeticiones). Sin perturbaciones, **D a ciegas rinde igual que el oráculo E** (63 % frente a 63 %) y F iguala al oráculo. Al entrenar también con dinámica que el modelo no describe (deslizamiento, holgura, retardos), **el oráculo E_pert supera a la política a ciegas** en 10 puntos con vehículos nuevos y 12 en los casos límite, y **su alumno F_pert, que deduce el vehículo del historial, lo iguala**: es el mejor modelo del estudio y el primer resultado positivo del paso F. El oráculo con resumen aprendido (E_lat) salió peor y no mejora separando sus redes. Antes: **pasos A, B y C**. A (sin variedad) memoriza su escenario y fuera de él casi nunca completa la maniobra (0–2 %). **B (viñedos variados) completa entre el 43 % y el 73 %** según la situación; su punto débil son las calles estrechas. **C (vehículos variados) maneja casi cualquier vehículo en el viñedo de siempre (94 %)**, pero falla en cuanto cambia el viñedo (2–10 %). |
| **Novedades (8 nov.)** | La conducción suave ya aprende en las 10 repeticiones: 9 % menos de tramos y 1 s menos, mismo éxito. **La solución clásica (Hybrid A* + seguidor) gana a la política aprendida en un vehículo ideal si lo conoce exactamente** (66 % frente a 58 %), **pero con dinámica no modelada gana el aprendizaje** (53 % frente a 43 %, y frente a 34 % si la clásica no conoce el vehículo). **Identificar el vehículo mientras conduce, sin etiquetas, reduce el error de la estimación un 14–28 %**, pero no aumenta las maniobras completadas; A-RMA y E_full tampoco. El motivo: conocer el vehículo vale 10 puntos y el alumno F_pert ya los recupera todos. JEPA como alarma no sirve (acierta como el azar al prever choques). |
| **Novedades (9 nov.)** | Volante por velocidad de giro: la mitad de brusco, mismo éxito, pero peor en los casos límite. Entrenar más o con una red mayor no mejora el oráculo. La alarma de movimiento real detecta la dinámica no modelada en 2 s (AUC 0,86), pero no los choques. La política aprendida y la clásica aciertan en escenarios distintos: juntas llegarían al 80 %. |
| **Novedades (9 nov., noche)** | **Solución híbrida, primer resultado:** la clásica conduce y la aprendida toma el relevo si se atasca. En la versión oráculo supera a las dos por separado (70 % frente a 66 % y 57 % sin perturbaciones). En la versión desplegable gana a la clásica (hasta 21 puntos) pero no a F_pert, aunque es más regular. |
| **Novedades (10 nov.)** | El selector al empezar no mejora al relevo: no se puede prever quién acertará. El RL residual sale peor que la clásica, porque al entrenar su seguidor no replanificaba; hacerlo como en el examen es demasiado lento para entrenar. **La mejor solución sigue siendo el relevo.** |
| **Novedades (10 nov., tarde)** | **Modelo del mundo aprendido:** prevé los choques del segundo siguiente con un AUC de 0,94 (las alarmas anteriores, 0,5), pero usarlo como escudo de F_pert completa menos maniobras (se repite: los umbrales probados eran demasiado bajos), y planificar solo con él (MPPI) no completa ninguna. |
| **Novedades (11 nov.)** | **El modelo del mundo, como alarma de parada, reduce los choques de F_pert a menos de la mitad** (del 40 % al 17 %) sin perder maniobras, y se detiene sin chocar en el 84–91 % de los escenarios imposibles. Como escudo no cambia nada, ni con umbrales bien escalados. Reentrenar con un camino guía con margen tampoco mejora: el techo de la política no está en la guía. |
| **Novedades (11 nov., tarde)** | **Imaginar antes de actuar, la mayor mejora del trabajo.** Cada medio segundo el vehículo simula, con el mapa y su vehículo estimado, cómo acabaría la maniobra con cada una de las 10 políticas entrenadas, y sigue la que mejor acaba. **Completa el 80 % de las maniobras posibles, frente al 58 % de F_pert**, y los choques bajan del 40 % al 5 %. Con las perturbaciones máximas, 72 % frente a 54 %. Supera también a la solución clásica que conoce el vehículo exacto (66 %). **Con 70 políticas en la reserva, 85 % (80 % y 75 % con perturbaciones).** |
| **Novedades (12 nov.)** | **El mejor resultado del trabajo: identificar el vehículo mientras conduce e imaginar con él.** Un filtro de partículas compara lo que hace el vehículo con lo que predice el simulador interno y estima el vehículo 5 veces mejor que el alumno. **Completa el 89 % de las maniobras posibles sin perturbaciones, el 85 % con las medias y el 80,5 % con las máximas** (F_pert: 58 / 58 / 53 %), y **casi nunca choca** (0,3–0,7 %, frente al 40 % de F_pert). Gana sobre todo con vehículos nuevos. Antes, imaginar también otros vehículos posibles ya había mejorado con perturbaciones (81 % y 77 %). |
| **Novedades (12 nov., tarde)** | **Retroceder y volver a intentarlo en vez de quedarse parado:** cuando prevé que ninguna política acabaría bien, imagina retroceder 2–3 s antes de cada una. **Completa el 95 % de las maniobras posibles sin perturbaciones, el 92 % con las medias y el 87,5 % con las máximas** (F_pert: 58 / 58 / 53 %), con 1–2 choques de cada 300 escenarios. |
| **Lo siguiente** | Nada en marcha. Pendiente: medir el tiempo de decisión en un ordenador como el del Twizy (hoy unos 460 ms por decisión en un núcleo del CESGA, con 500 ms disponibles). La prueba en el Twizy real se deja para más adelante. |

<p align="center">
  <img src="media/paso_A_escena.gif" alt="El vehículo sale de una calle, maniobra en la cabecera en tres tramos y entra en la calle siguiente" width="260">
</p>
<p align="center"><sub>Lo que hace hoy la política aprendida. Línea continua: hacia delante; discontinua: marcha atrás.</sub></p>

---

## 1. El problema, explicado

### Qué es un cambio de calle

Un viñedo está plantado en **filas** paralelas de cepas. Entre dos filas queda un pasillo, la **calle**, por donde circula el vehículo. Al final de las filas hay una franja libre, la **cabecera**, que sirve para dar la vuelta.

Cuando el vehículo termina de recorrer una calle tiene que:

1. salir de la calle hacia la cabecera,
2. girar en la cabecera, que suele ser estrecha,
3. entrar en la calle siguiente (o en una más lejana) mirando en sentido contrario,

todo ello **sin tocar las cepas** y terminando bien alineado con la calle de destino. Es lo que se llama un *headland turn*, o cambio de calle. Un robot que inspecciona un viñedo lo repite al final de cada hilera, cientos de veces al día.

### Cómo se resuelve hoy

La solución clásica tiene dos piezas:

- **Un planificador** calcula de antemano un camino geométrico válido, normalmente con curvas de Dubins, que son el camino más corto respetando un radio de giro mínimo.
- **Un controlador de seguimiento** (por ejemplo, Pure Pursuit) mueve el volante y el acelerador para seguir ese camino.

Funciona bien si el modelo del vehículo es exacto. El problema es que el vehículo real **no se comporta exactamente como el modelo**: tarda en responder a las órdenes, el terreno cambia y cada unidad es un poco distinta.

### Qué propone este trabajo

Usar **aprendizaje por refuerzo** (RL, por sus siglas en inglés). En lugar de programar la maniobra, el vehículo la **aprende por ensayo y error en un simulador**:

- En cada instante, la **política** (una red neuronal) mira dónde está el vehículo y decide qué velocidad y qué ángulo de volante pedir.
- El simulador le devuelve una **recompensa**: positiva si se acerca a completar la maniobra y muy positiva si la completa, y negativa si choca o tarda demasiado.
- Tras millones de intentos, la política aprende qué decisiones llevan a completar la maniobra.

El riesgo del RL es el contrario al de la solución clásica: una política entrenada siempre en el mismo escenario puede **fallar en cuanto el viñedo o el vehículo cambian**. El estudio se centra precisamente en eso.

---

## 2. El plan del estudio

La idea central es la **aleatorización de dominio**: durante el entrenamiento se cambian a propósito las condiciones (anchura de la cabecera, separación entre calles, tamaño del vehículo, rapidez con la que responde…) para que la política aprenda a funcionar en muchas situaciones y no solo en una.

Se entrenan seis políticas que solo se diferencian en **qué cambia durante el entrenamiento**:

| Paso | Qué cambia al entrenar | Para qué sirve |
|---|---|---|
| **A** | Nada: siempre el mismo viñedo y el mismo vehículo | Referencia inferior: lo mínimo que se puede esperar |
| **B** | El viñedo (cabecera, separación y calle de destino) | Medir el efecto de la variedad geométrica |
| **C** | El vehículo (tamaño, giro máximo, rapidez de respuesta) | Medir el efecto de la variedad del vehículo |
| **D** | Las dos cosas a la vez | La condición más realista; ver si los efectos se suman |
| **E** | Las dos cosas, y además se le dice a la política cómo son el viñedo y el vehículo | Referencia superior ("oráculo"): lo máximo alcanzable |
| **F** | Las dos cosas; la política no lo sabe, pero **lo deduce** de cómo responde el vehículo mientras conduce | Aportación propia: cuánto de la ventaja de E se recupera sin conocer los datos |

Analogía, en forma de conductores que practican de forma distinta:

- **A** practica siempre en el mismo viñedo con el mismo coche.
- **B** cambia de viñedo pero no de coche; **C**, de coche pero no de viñedo.
- **D** cambia de las dos cosas.
- **E** cambia de las dos y además le dicen de antemano cómo es cada una.
- **F** no recibe esa información: la intuye al notar cómo responde el coche.

Después, todas se someten al **mismo examen** en cinco situaciones: condiciones parecidas a las del entrenamiento, viñedos nunca vistos, vehículos nunca vistos, ambas cosas a la vez, y casos al límite de lo físicamente posible (por ejemplo, una cabecera demasiado estrecha para un vehículo que gira poco). Se compara también con la solución clásica.

---

## 3. El vehículo y el simulador

### El Twizy real

Datos tomados del artículo del grupo del CSIC (Bengochea-Guevara et al., *Smart Agricultural Technology*, 2025):

- Coche eléctrico urbano adaptado: volante, acelerador y freno controlados por ordenador.
- Software basado en **ROS** (el estándar de robótica), localización con **GPS de alta precisión (RTK)**.
- Circula por el viñedo a **1–3 km/h**.
- Mide 2,32 × 1,19 m (1,23 m con las ruedas de campo).
- Puede ir marcha atrás, pero la marcha se cambia **simulando la pulsación de un botón**, así que cambiar de sentido no es instantáneo.

### Qué se simula

El simulador reproduce lo esencial del vehículo:

- **Cómo se mueve:** el modelo "bicicleta", el estándar para coches de dirección delantera. La posición cambia según la velocidad y el ángulo del volante.
- **Que no responde al instante:** cuando se pide una velocidad o un ángulo de volante, el vehículo tarda unas décimas de segundo en alcanzarlos.
- **Su tamaño real:** se comprueba si alguna parte del coche toca una fila de cepas, no solo su centro.
- **El cambio de marcha:** para pasar de adelante a atrás, el coche tiene que parar y esperar 1 segundo.
- **Su velocidad real:** como máximo 3 km/h hacia delante y 1,8 km/h marcha atrás.

La política decide **10 veces por segundo**.

### Un hallazgo importante

Con el tamaño real del Twizy y una cabecera de 6 m, **no existe ninguna forma de cambiar de calle yendo solo hacia delante**: el coche no cabe en la cabecera en un solo giro. La maniobra tiene que hacerse en **tres tramos** (adelante, atrás, adelante), como un cambio de sentido en una calle estrecha. Esto la hace mucho más difícil de aprender.

<p align="center">
  <img src="media/escenarios_dr.png" alt="Cuatro escenarios distintos de viñedo y vehículo" width="760">
</p>
<p align="center"><sub>Ejemplos de escenarios que verán los pasos B–F: cambian la cabecera, la separación entre calles, la calle de destino y el vehículo.</sub></p>

---

## 4. Diario de trabajo

### 19 de octubre: punto de partida y simulador realista

**Situación inicial.** Había un primer código con el simulador y una política del paso A que funcionaba, pero en un simulador muy simplificado: el coche era un punto, iba a 7 km/h y cambiaba de marcha al instante.

**Qué se hizo:**

- **Revisión y orden del código**, con la documentación actualizada y el primer registro en el control de versiones (git).
- **Lectura del artículo del Twizy** para tomar datos reales: velocidad, dimensiones, software y forma de cambiar de marcha.
- **Simulador ajustado al Twizy:** velocidad real, tamaño real del coche para detectar choques y espera al cambiar de marcha.
- **Planificador de referencia (Hybrid A\*)**: un algoritmo clásico que busca un camino válido teniendo en cuenta el tamaño del coche. Demostró que la maniobra sigue siendo posible, pero solo en tres tramos (11,3 m).
- **Visualizador** que genera animaciones de cada intento.

**Problema de infraestructura.** El entorno de Python dejaba de funcionar una y otra vez. La causa era que el proyecto estaba en OneDrive y **el antivirus en la nube de la universidad ponía en cuarentena archivos de librerías matemáticas**. Se trasladó el proyecto a una carpeta local (`C:\dev\HeadlandRL`).

### 19–21 de octubre: siete intentos hasta que aprendió

Con el simulador realista, la política dejó de aprender la maniobra. Cada intento de entrenamiento (de 10 a 25 minutos) reveló un problema distinto:

| # | Qué pasó | Por qué | Qué se cambió |
|---|---|---|---|
| 1 | El coche **se quedaba parado** | Al principio la política prueba acciones al azar; con la nueva velocidad, eso hacía que pidiera adelante y atrás alternativamente, frenando para cambiar de marcha sin llegar a hacerlo nunca. Quedarse quieto le salía "más barato" que chocar. | Exploración más suave y coherente en el tiempo. |
| 2 | Aprendía el final de la maniobra, pero no el tramo marcha atrás | Para ir marcha atrás hay que parar, esperar 1 s y retroceder alejándose del objetivo, sin ninguna recompensa a la vista. Demasiado difícil de descubrir por azar. | Se probó a empezar con el cambio de marcha instantáneo e ir haciéndolo más lento. |
| 3 | Seguía sin aprender el tramo marcha atrás | Incluso con el cambio de marcha instantáneo, la **recompensa castigaba ir marcha atrás**: premiaba acercarse al objetivo, y ese tramo aleja. | Recompensa por **avanzar a lo largo del camino de referencia** en vez de por acercarse; decisiones 10 veces por segundo en vez de 20. |
| 4 | **Hacía trampa**: avanzaba y retrocedía en el mismo sitio, 22 cambios de marcha | La ida y la vuelta de la maniobra pasan por la misma zona; oscilando allí, la medida de avance subía sin avanzar de verdad. | Solo cuenta el avance en el sentido de marcha que toca, y cada cambio de marcha resta puntos. |
| 5 | Aprendió el primer tramo y el cambio de marcha, pero **retrocedía en línea recta** y chocaba | El entrenamiento iba haciendo el ejercicio más difícil **a ritmo fijo**, aprendiera o no. El tramo marcha atrás pasó sin que diera tiempo a aprenderlo. | **Currículo adaptativo**: solo se pasa a un ejercicio más difícil cuando el actual sale bien el 60 % de las veces. |
| 6 | Por fin aprendió el tramo marcha atrás, pero **fallaba en el examen** | Para facilitar el aprendizaje se había rebajado la velocidad máxima y relajado la precisión exigida, ligado al avance del currículo. Como el currículo se estancó, nunca llegó a entrenar en las condiciones reales del examen. | Entrenar **siempre en las condiciones reales**; lo único que se gradúa es el punto de partida. |
| 7 | ✅ **Completa la maniobra el 100 % de las veces** | | |

**La técnica clave: empezar por el final.** Explorando al azar, el coche choca siempre y nunca descubre una maniobra de tres tramos. Por eso se usa el camino del planificador como guía, de una forma concreta (*backplay*):

- Al principio, el coche aparece **casi al final** del camino, muy cerca del objetivo, y solo tiene que aprender el último trozo.
- Cuando lo domina, aparece **un poco antes**, y así sucesivamente.
- Al final, sale desde el principio y hace la maniobra entera.

Es como aprender una pieza de piano empezando por los últimos compases. El camino solo se usa para elegir dónde empieza cada intento: **la política no copia al planificador**, encuentra su propia forma de conducir.

**Mejoras de velocidad.** Se aceleró el entrenamiento unas 4 veces: varios intentos en paralelo usando todos los núcleos del procesador, y una corrección en el simulador que desperdiciaba tiempo al reiniciar cada intento. Un entrenamiento completo pasó a durar unos 15 minutos en un portátil.

**Sobre el servidor DGX de la universidad.** Se valoró y, con el código actual, no compensa: el portal da 4 núcleos de procesador y la tarjeta gráfica no ayuda con redes tan pequeñas, así que el portátil, con 10 núcleos, es más rápido. Tendría sentido más adelante si se reescribe el simulador para la tarjeta gráfica y se lanzan los muchos entrenamientos del estudio completo.

### 21 de octubre: resultado del paso A y publicación

**Resultado** (escenario de entrenamiento, mismo viñedo y mismo vehículo):

| Medida | Resultado |
|---|---|
| Maniobras completadas | **20 de 20** (y 50 de 50 añadiendo algo de aleatoriedad a las decisiones) |
| Precisión al llegar | 0,27 m y 3,1° (se exigía menos de 0,30 m y 10°) |
| Duración | 21,5 s, 11,2 m recorridos, 2 cambios de marcha |

<p align="center">
  <img src="media/paso_A.gif" alt="Maniobra con gráficas de velocidad, volante y marcha" width="720">
</p>
<p align="center"><sub>A la derecha, la orden (gris) y la respuesta real del vehículo (rojo) en velocidad y volante, y la marcha engranada.</sub></p>

**Publicación.** El código se subió a GitHub (repositorio público `pepert03/HeadlandRL`) con un README en inglés. Los documentos del TFM (propuesta, anexo y documentos de la tutora) se **excluyeron** del repositorio público.

### 22 de octubre: el examen del paso A

**Qué es el examen.** Para saber si una política generaliza hay que ponerla en escenarios que no ha visto. La propuesta define cinco situaciones; se ha añadido una sexta de control:

| Situación | Qué cambia respecto al entrenamiento | Escenarios |
|---|---|---|
| Dentro de distribución | Viñedo y vehículo variados, pero **dentro** de los rangos con los que se entrenarán B–F | 60 |
| Fuera de distribución: geometría | El vehículo dentro de rango; algo del viñedo **fuera** (cabecera de hasta 13 m, calles de hasta 3,8 m, hasta 6 calles de distancia) | 60 |
| Fuera de distribución: dinámica | El viñedo dentro de rango; algo del vehículo **fuera** (más grande o más pequeño, gira más o menos, responde más lento) | 60 |
| Fuera de distribución: ambas | Algo fuera en los dos | 60 |
| Frontera de factibilidad | Vehículos que giran poco y cabeceras estrechas, justo alrededor del límite de lo posible | 40 |
| Nominal con ruido (control) | El mismo escenario del entrenamiento, saliendo con un pequeño desvío (unos 15 cm y 5°) | 20 |

Decisiones tomadas para construirlo:

- **Un conjunto fijo de 300 escenarios**, guardado en un archivo (`data/eval/eval_set_v1.json`). Todas las políticas (A–F y la solución clásica) se examinarán exactamente en los mismos casos, así que las diferencias se deberán al método y no a la suerte.
- **¿Es posible la maniobra?** Para cada escenario, el planificador busca una maniobra válida. Un hallazgo: con marcha atrás, casi cualquier cabecera admite una maniobra **a base de muchos tramos** (hasta 10 con una cabecera de 1,5 m), algo que no es aceptable en la práctica. Por eso se considera posible solo si existe una maniobra de **como mucho 5 tramos**. Con ese criterio, en la frontera hay 17 escenarios posibles y 23 imposibles, un reparto equilibrado.
- **Se descartan los escenarios en los que el vehículo ya empieza chocando**, que no son un examen sino un caso imposible: 34 de 334, casi siempre por calles estrechas.
- **Qué se mide:** maniobras completadas, choques (por separado), precisión al llegar, tiempo, distancia, holgura con las filas, brusquedad de las órdenes, número de tramos y, en la frontera, si **reconoce** los casos imposibles (no chocar en ellos).

**Resultado del paso A:**

| Situación | Completa la maniobra | Choca | Se queda sin tiempo |
|---|---|---|---|
| Dentro de distribución | 2 % | 93 % | 5 % |
| Fuera de distribución: geometría | 0 % | 97 % | 3 % |
| Fuera de distribución: dinámica | 0 % | 90 % | 10 % |
| Fuera de distribución: ambas | 2 % | 88 % | 10 % |
| Frontera de factibilidad | 0 % | 100 % | 0 % |
| Nominal con ruido (control) | **40 %** | 60 % | 0 % |

En la frontera no reconoce ninguno de los 23 casos imposibles: los intenta y choca.

**Qué significa.** La política del paso A **se ha aprendido una trayectoria de memoria** en lugar de una forma de conducir:

- **Repite la misma maniobra aunque el destino esté en otra calle.** En la imagen de la derecha, la calle de destino está a dos calles, pero el vehículo hace exactamente el giro del entrenamiento y acaba frente a la calle de al lado.
- **No corrige los desvíos.** Saliendo solo 15 cm desplazado de su posición habitual, hace la maniobra correcta pero entra en la calle de destino unos 60 cm torcido y pisa la fila (imagen de la izquierda). Incluso cuando acierta, pasa a 4 cm de las cepas.
- Los dos únicos aciertos fuera de su escenario son casos casi idénticos a él.

<p align="center">
  <img src="media/examen_A_nominal_fallo.gif" alt="Escenario de entrenamiento con un pequeño desvío inicial: entra torcido en la calle de destino y choca" width="250">
  &nbsp;&nbsp;
  <img src="media/examen_A_id_fallo.gif" alt="Destino a dos calles: repite la maniobra del entrenamiento y acaba frente a la calle equivocada" width="250">
</p>
<p align="center"><sub>Izquierda: su escenario de entrenamiento con un pequeño desvío inicial; choca al entrar. Derecha: destino a dos calles; repite el giro aprendido y acaba en la calle equivocada. El rectángulo discontinuo marca dónde debía terminar.</sub></p>

Esto es **lo esperado y lo deseable para el paso A**: es la referencia inferior, la que muestra lo que pasa si se entrena sin variedad. El resto del estudio (B–F) mide cuánto de esta fragilidad se corrige al entrenar con variedad. El caso del ruido inicial, además, anticipa algo importante para el vehículo real: el GPS y la posición de salida nunca son exactos.

### 23 de octubre: cinco repeticiones del paso A

**Por qué repetir.** En aprendizaje por refuerzo hay mucho azar: los valores iniciales de la red, las acciones que prueba al explorar y el orden en que practica. Dos entrenamientos con la misma configuración pueden acabar en políticas distintas. Cada repetición usa una **semilla** distinta, que fija ese azar. Con varias se puede saber cuánto de un resultado es fiable y cuánto es suerte; el protocolo lo exige.

**Resultado** (porcentaje de maniobras completadas en el examen):

| Situación | Sem. 0 | Sem. 1 | Sem. 2 | Sem. 3 | Sem. 4 | Media ± desviación |
|---|---|---|---|---|---|---|
| Dentro de distribución | 2 | 5 | 2 | 0 | 2 | 2 ± 2 |
| Fuera de distribución: geometría | 0 | 2 | 2 | 0 | 3 | 1 ± 1 |
| Fuera de distribución: dinámica | 0 | 0 | 0 | 0 | 0 | 0 ± 0 |
| Fuera de distribución: ambas | 2 | 0 | 0 | 0 | 2 | 1 ± 1 |
| Frontera de factibilidad | 0 | 0 | 0 | 0 | 0 | 0 ± 0 |
| Nominal con ruido (control) | 40 | 80 | 80 | **0** | 60 | 52 ± 33 |

**Qué se aprende:**

- **La conclusión del paso A es sólida:** las cinco repeticiones memorizan su trayectoria y fallan fuera de su escenario.
- **La tolerancia a un pequeño desvío al salir depende mucho del azar del entrenamiento:** del 40 % al 80 %. Con una sola repetición se habría sacado una conclusión equivocada en cualquier sentido.
- **Una de cada cinco repeticiones (la semilla 3) no llegó a aprender la maniobra.** Su currículo se quedó atascado justo antes del tramo marcha atrás; sin conseguir avanzar, la política acabó olvidando también lo que ya sabía. Es un aviso: la forma de entrenar todavía no es del todo fiable.

**Corrección para los siguientes pasos.** Ahora el currículo también puede **retroceder**: si la política pasa mucho tiempo sin acertar desde el punto de partida actual, vuelve a uno anterior que ya domina, en lugar de insistir hasta olvidarlo todo. Se usará en el paso B. Para que la comparación entre condiciones sea justa, habría que repetir también el paso A con esta corrección.

---

### 23 de octubre: el paso B, entrenar con viñedos variados

**Qué cambia respecto al paso A.** En cada intento de entrenamiento el viñedo es distinto: separación entre calles de 1,8 a 3,2 m, cabecera de 3 a 10 m, destino de 1 a 4 calles de distancia y un pequeño desvío al salir. El vehículo sigue siendo siempre el Twizy. Todo lo demás (red neuronal, algoritmo, recompensa) es idéntico a A, para que la comparación sea justa.

**Qué hizo falta construir:**

- **Una biblioteca de viñedos con su camino guía.** La técnica de "empezar por el final" necesita un camino de referencia para cada viñedo, y calcularlo en cada intento sería demasiado lento (hasta 40 s por viñedo). Se precalcularon 2000 viñedos en paralelo (67 minutos). De ellos, 1971 admiten una maniobra de 5 tramos o menos: 858 se resuelven con un solo giro hacia delante y 920 necesitan tres tramos con marcha atrás. Otros 308 viñedos se descartaron porque el coche ni siquiera cabía en la calle de salida.
- **Un currículo que también retrocede**, para evitar el atasco que tuvo una de las repeticiones del paso A.
- **Puntos de guardado:** el entrenamiento de B dura más de una hora y el ordenador lo cortó varias veces por falta de memoria. Ahora guarda su estado cada pocos minutos y se puede reanudar donde se quedó.

**Decisiones provisionales**, a confirmar con los directores: la política **no ve** la anchura de la cabecera ni la separación entre calles (como dice la propuesta: solo el oráculo E las recibe), y solo se entrena con viñedos posibles.

**Resultado del examen** (mismos 300 escenarios que el paso A; porcentaje de maniobras completadas):

| Situación | Paso A (media de 5) | **Paso B** (1 semilla) |
|---|---|---|
| Dentro de distribución | 2 % | **53 %** |
| Fuera de distribución: geometría | 1 % | **73 %** |
| Fuera de distribución: dinámica | 0 % | **43 %** |
| Fuera de distribución: ambas | 1 % | **55 %** |
| Frontera de factibilidad (casos posibles) | 0 % | **47 %** |
| Nominal con ruido (control) | 52 % | **85 %** |

**Qué significa:**

- **Entrenar con viñedos variados cambia el resultado por completo.** B ya no memoriza una trayectoria: adapta el giro a la distancia del destino y a la cabecera (imagen izquierda).
- **También mejora con vehículos distintos (43 %), aunque nunca los ha visto.** Al aprender a corregir sobre la marcha, tolera mejor que el vehículo responda de otra forma.
- **Su punto débil son las calles estrechas:** con calles de 2,2 m o menos completa solo el 3 %, frente al 83 % con calles de 2,6 a 3,0 m. El coche mide 1,23 m de ancho y en una calle de 2,2 m le quedan 24 cm a cada lado: llega a la calle algo torcido y toca la fila (imagen derecha). También le cuestan las cabeceras estrechas (24 %) y las maniobras con marcha atrás (43 %, frente a 65 % con un solo giro).
- **Sigue sin reconocer los casos imposibles:** los intenta y choca.
- **Conduce más suave en velocidad que A**, pero mueve más el volante.

<p align="center">
  <img src="media/examen_B_id_exito.gif" alt="Paso B: destino a dos calles, adapta el giro y entra recto" width="250">
  &nbsp;&nbsp;
  <img src="media/examen_B_calle_estrecha_fallo.gif" alt="Paso B: calle estrecha de 2,05 m, llega torcido y toca la fila" width="250">
</p>
<p align="center"><sub>Izquierda: destino a dos calles; B adapta el giro (A repetía siempre el mismo). Derecha: calle de 2,05 m; llega en ángulo y toca la fila al entrar.</sub></p>

**Qué maniobras hace.** La misma política elige maniobras muy distintas según el viñedo, sin que nadie le diga cómo es:

<p align="center">
  <img src="media/galeria_B.gif" alt="Seis maniobras distintas del paso B según la cabecera, la separación y la calle de destino" width="760">
</p>
<p align="center"><sub>Seis viñedos del examen elegidos automáticamente para que las maniobras sean lo más distintas posible. Con cabecera ancha y destino lejano, un solo arco; con cabecera estrecha o destino cercano, maniobra de varios tramos con marcha atrás.</sub></p>

**Un comportamiento a corregir: los "ajustes de aparcamiento".** En algunos viñedos, al llegar cerca del objetivo, la política se alinea a base de muchos vaivenes cortos adelante y atrás (hasta 12, de unos 30 cm cada uno), como quien aparca a toques. Consigue completar la maniobra, pero tarda más y no es una conducción aceptable en un vehículo real, donde cada cambio de marcha cuesta un segundo. Penalizar más los cambios de marcha, o llegar a la calle mejor alineado, debería reducirlo.

**Cautela:** es una sola repetición. Hay que entrenar varias semillas de B para saber cuánto de esta mejora es estable.

### 30 de octubre: el paso C, entrenar con vehículos variados

**Qué cambia respecto al paso A.** Ahora es el viñedo el que no cambia (el de siempre: cabecera de 6 m y destino en la calle de al lado), y lo que varía en cada intento es **el vehículo**: distancia entre ejes de 1,4 a 2,0 m, giro máximo de las ruedas de 20° a 35°, y lo que tardan en responder el acelerador (0,1–0,5 s) y la dirección (0,2–0,8 s). Con eso, el radio de giro mínimo va de unos 2 m a casi 6 m: algunos vehículos giran como un coche pequeño y otros como un tractor grande. La política **no sabe** qué vehículo le ha tocado; tiene que deducirlo por cómo responde. Todo lo demás es idéntico a A y B.

**Qué hizo falta:** una biblioteca de 2000 vehículos con su camino guía, como en B. Tardó más (2 h 9 min): con la cabecera fija de 6 m, los vehículos que giran poco necesitan maniobras de 4 o 5 tramos, y el planificador tarda más en encontrarlas. Las 2000 resultaron posibles: 21 de un solo giro, 1832 de tres tramos y 147 de cuatro o cinco. El entrenamiento (10 millones de pasos, igual que B) se cortó dos veces por falta de memoria y se reanudó desde el último punto de guardado.

**Resultado 1: con el viñedo de siempre, maneja casi cualquier vehículo.** Prueba con 200 vehículos al azar de los rangos de entrenamiento, todos en el viñedo nominal:

| | Paso A | Paso B | **Paso C** |
|---|---|---|---|
| Todos los vehículos | 6 % | 84 % | **94 %** |
| Los que giran mejor (radio < 3,3 m) | 0 % | 75 % | **100 %** |
| Los que giran peor (radio > 3,3 m) | 13 % | 93 % | **89 %** |

**Resultado 2: el examen general** (mismos 300 escenarios que A y B; porcentaje de maniobras completadas):

| Situación | Paso A (media de 5) | Paso B | **Paso C** |
|---|---|---|---|
| Dentro de distribución | 2 % | 53 % | **10 %** |
| Fuera de distribución: geometría | 1 % | 73 % | **2 %** |
| Fuera de distribución: dinámica | 0 % | 43 % | **7 %** |
| Fuera de distribución: ambas | 1 % | 55 % | **2 %** |
| Frontera de factibilidad (casos posibles) | 0 % | 47 % | **24 %** |
| Nominal con ruido (control) | 52 % | 85 % | **95 %** |

**Qué significa:**

- **C aprende lo que se le enseña, y solo eso.** Con el viñedo de siempre maneja vehículos muy distintos, incluidos todos los de giro cerrado. Pero en el examen casi todos los escenarios cambian también el viñedo (otra separación, otra cabecera, otra calle de destino), y ahí C repite la maniobra que conoce y choca, igual que A.
- **Por qué B supera a C en el examen:** el examen varía viñedo y vehículo a la vez, y lo que más cambia el resultado es el viñedo. Aprender a adaptarse al viñedo (B) sirve también, en parte, para vehículos distintos; aprender a adaptarse al vehículo (C) no sirve para viñedos distintos.
- **Es exactamente la pregunta que debe responder el paso D:** si entrenar con ambas variaciones a la vez suma lo mejor de B y de C.
- **C conduce más suave que B:** mueve el volante unas ocho veces menos entre un instante y el siguiente, y casi siempre resuelve la maniobra en 3 tramos limpios.

<p align="center">
  <img src="media/galeria_C.gif" alt="Seis vehículos distintos, cada uno con un dibujo y un color, haciendo el mismo cambio de calle" width="760">
</p>
<p align="center"><sub>La misma política con seis vehículos distintos (elegidos automáticamente para que sean lo más diferentes posible). El dibujo y el color son solo para distinguirlos; lo que cambia de verdad es la distancia entre ejes, el giro máximo y lo que tardan en responder. Cada uno ajusta la maniobra a su radio de giro.</sub></p>

**Cautela:** como en B, es una sola repetición.

### 4 de noviembre: superordenador, pasos D y E, y el paso F

**Un superordenador para las repeticiones.** Hasta ahora todo se entrenaba en el portátil, de uno en uno, y el ordenador cortaba los procesos largos por falta de memoria. Con la cuenta de un director en el **CESGA** (Centro de Supercomputación de Galicia, superordenador FinisTerrae III) cada entrenamiento va a un ordenador distinto y se pueden lanzar todos a la vez. Lo que en el portátil serían unos dos días de cálculo allí son un par de horas. La biblioteca de escenarios de D y E, que en el portátil iba a tardar más de dos horas, se calculó allí en 15 minutos.

**Pasos D y E, en orden inverso.** D (viñedo y vehículo variados, sin ver nada) y E (lo mismo, pero recibiendo los datos reales) usan los mismos escenarios. Se lanzó E primero porque es la versión fácil: si E no aprendiera, D tampoco lo haría, y habría que revisar la tarea antes de seguir.

**Repetir A en igualdad de condiciones (A2).** A se entrenó con menos pasos y sin el currículo que retrocede, y una de sus 5 repeticiones no aprendió. A2 repite A con exactamente el mismo entrenamiento que B–F, para que la comparación sea justa.

**Antes del paso F, una revisión de lo que se hace en el mundo** (detalle en [estado_del_arte.md](estado_del_arte.md)). Tres conclusiones guiaron el diseño:

- **El historial delata al vehículo, pero no al viñedo.** Viendo cómo responde a las órdenes (cuánto tarda en acelerar o en girar el volante, cuánto gira con un ángulo dado) se puede deducir cómo es el vehículo. Pero nada en ese historial dice si la cabecera es ancha o estrecha. Pedirle eso a F sería pedirle lo imposible. En la realidad, además, el viñedo se conoce de antemano por el mapa GNSS. Así que **F recibe la geometría del mapa y solo deduce el vehículo** (y se examina también a ciegas, para comparar).
- **La técnica de referencia es RMA**, usada en robots con patas: un "alumno" aprende a deducir lo que el oráculo sabía, mirando solo el historial reciente, y le pasa su estimación al oráculo, que conduce como siempre.
- **JEPA aporta algo que RMA no puede:** aprender sin etiquetas. RMA necesita saber los parámetros reales para aprender, y en el Twizy real nadie los sabe. Un objetivo tipo JEPA aprende prediciendo cómo evolucionará el propio historial, sin etiquetas, así que en el futuro podría ajustarse con datos reales del Twizy. No se ha encontrado este uso de JEPA en vehículos agrícolas ni de tipo coche.

**El paso F, tal como se ha construido:**

1. Un **alumno** mira las últimas 32 décimas de segundo (3,2 s): qué órdenes se dieron y cómo respondió el vehículo.
2. De ahí **estima los datos del vehículo** (distancia entre ejes, giro máximo, retardos del acelerador y de la dirección).
3. Le pasa la estimación, junto con la geometría del mapa, al **oráculo E**, que no se modifica y conduce como si conociera el vehículo.
4. El alumno aprende **conduciendo él mismo** (técnica DAgger): en cada ronda conduce con sus estimaciones, se registra qué habría tenido que estimar, y se corrige. Así aprende también de sus propios errores.

**Tres variantes, para poder sacar conclusiones:**

| Variante | Qué es | Qué pregunta responde |
|---|---|---|
| **F** | El alumno descrito arriba (estilo RMA) | ¿Deducir el vehículo sobre la marcha se acerca al oráculo? |
| **F-JEPA** | Igual, pero además aprende a predecir el futuro de su propio historial | ¿El aprendizaje sin etiquetas ayuda o al menos no estorba? (base para adaptarse luego con datos reales) |
| **D con memoria** | D a ciegas, pero viendo el mismo historial de 3,2 s, sin oráculo ni alumno | ¿Basta con darle memoria a la política, o hace falta el oráculo? |

**Un diagnóstico previo: cuánto vale la información.** Al oráculo E se le examina también dándole valores "medios" en lugar de los reales, primero solo los del vehículo y después todos. Si E rinde igual con valores medios del vehículo, saber cómo es el vehículo no aporta nada y F no puede mejorar. Si rinde mucho peor, hay margen. Es la vara de medir del paso F.

**Resultados (5 repeticiones de cada paso).** Porcentaje de maniobras completadas en los escenarios posibles, media ± dispersión entre repeticiones. Para D, E y F se excluye la repetición 1: su oráculo E no terminó de aprender (el currículo se quedó a mitad de maniobra), y los dos F de esa repetición heredaron el fallo de su profesor.

| Paso | Dentro de distr. | OOD geometría | OOD dinámica | OOD ambas | Frontera | Nominal + ruido |
|---|---|---|---|---|---|---|
| A2 (sin variedad) | 3 ± 1 | 1 ± 2 | 1 ± 2 | 1 ± 1 | 4 ± 3 | 68 ± 34 |
| B (viñedos) | 57 ± 2 | **70 ± 7** | 42 ± 3 | 52 ± 9 | 45 ± 7 | 72 ± 38 |
| C (vehículos) | 11 ± 1 | 3 ± 2 | 8 ± 2 | 2 ± 1 | 27 ± 10 | **98 ± 3** |
| D (ambas, a ciegas) | 60 ± 5 | 59 ± 14 | 49 ± 9 | 52 ± 6 | 29 ± 13 | 55 ± 20 |
| E (oráculo) | 63 ± 7 | 61 ± 18 | 50 ± 7 | 49 ± 6 | 32 ± 20 | 75 ± 22 |
| E con vehículo "medio" | 57 ± 11 | 55 ± 19 | 42 ± 11 | 42 ± 3 | 22 ± 19 | 74 ± 25 |
| **F (mapa + vehículo estimado)** | **65 ± 4** | 52 ± 7 | **54 ± 7** | 45 ± 6 | 37 ± 13 | 80 ± 16 |
| F-JEPA (mapa) | 64 ± 6 | 58 ± 11 | 53 ± 9 | 48 ± 6 | 34 ± 19 | **86 ± 16** |
| F a ciegas | 58 ± 14 | 49 ± 11 | 46 ± 9 | 51 ± 6 | 24 ± 8 | 41 ± 31 |

**Qué significa:**

- **El oráculo apenas supera a D.** Saberlo todo da solo 2–3 puntos más que ir a ciegas. Es lo que predecía la revisión bibliográfica, y lo que ya sugería C: la política aprende a corregir sobre la marcha, y conocer los parámetros exactos aporta poco.
- **Saber cómo es el vehículo vale unos 6–8 puntos** para el oráculo: si se le dan valores medios en lugar de los reales, baja de 63 a 57 dentro de distribución y de 50 a 42 con vehículos nuevos.
- **F recupera esa información deduciéndola de cómo responde el vehículo**: iguala o supera ligeramente al oráculo (65 frente a 63; 54 frente a 50 con vehículos nuevos) sin conocer los parámetros. Es el resultado esperado del método RMA.
- **F-JEPA rinde igual que F en simulación**, como se esperaba: el aprendizaje sin etiquetas no estorba. Su ventaja tendría que verse con dinámica que el simulador no modela o con datos reales.
- **La geometría del mapa importa**: F a ciegas pierde 7 puntos dentro de distribución y casi la mitad en el caso nominal.
- **Cautela**: con 4 repeticiones, las diferencias entre D, E y F (2–5 puntos) están dentro de la dispersión. Para afirmarlas hacen falta más repeticiones o un examen más grande.

**Dos entrenamientos que no salieron:**

- **Una repetición de E** no terminó el currículo en 10 millones de pasos (se quedó a mitad de maniobra). La fiabilidad del entrenamiento, más que el método, es ahora el mayor problema.
- **D con memoria no aprendió** en ninguna repetición (4 %): con el historial de 3,2 s la entrada pasa de 12 a 460 números y la red pequeña avanza mucho más despacio por el currículo (se quedó a mitad). No dice nada sobre si la memoria ayuda; habría que darle un codificador como el de F o más pasos.

**A2 confirma el arreglo del currículo**: las 5 repeticiones completan la maniobra, pero la política sigue siendo frágil ante pequeños desvíos en la salida (entre el 10 % y el 95 % según la repetición).

### 4 de noviembre (tarde): diez repeticiones y dinámica no modelada

**La repetición fallida de E, recuperada.** Se continuó su entrenamiento hasta 15 millones de pasos y esta vez completó el currículo (60 % dentro de distribución, como las demás). Sus dos F se reentrenaron con ella. Además se añadieron **5 repeticiones más** de D, E, F y F-JEPA, hasta 10 de cada uno.

**Resultados con 10 repeticiones** (D, E, F, F-JEPA) y 5 (el resto):

| Paso | Dentro de distr. | OOD geometría | OOD dinámica | OOD ambas | Frontera | Nominal + ruido |
|---|---|---|---|---|---|---|
| B (viñedos) | 57 ± 2 | **70 ± 7** | 42 ± 3 | 52 ± 9 | **45 ± 7** | 72 ± 38 |
| C (vehículos) | 11 ± 1 | 3 ± 2 | 8 ± 2 | 2 ± 1 | 27 ± 10 | **98 ± 3** |
| **D (ambas, a ciegas)** | 63 ± 4 | 63 ± 11 | 50 ± 8 | **58 ± 12** | 39 ± 12 | 76 ± 23 |
| E (oráculo) | 63 ± 5 | 54 ± 14 | 51 ± 5 | 49 ± 9 | 32 ± 16 | 70 ± 25 |
| E con vehículo "medio" | 57 ± 8 | 51 ± 16 | 41 ± 8 | 39 ± 9 | 26 ± 17 | 71 ± 21 |
| E con todo "medio" | 51 ± 11 | 43 ± 13 | 38 ± 9 | 36 ± 7 | 18 ± 10 | 55 ± 29 |
| F (mapa + vehículo estimado) | **65 ± 4** | 54 ± 12 | **52 ± 5** | 47 ± 11 | 35 ± 10 | 80 ± 13 |
| F-JEPA (mapa) | **65 ± 5** | 55 ± 10 | 51 ± 6 | 50 ± 9 | 36 ± 13 | **81 ± 18** |
| F a ciegas | 58 ± 9 | 42 ± 12 | 47 ± 7 | 45 ± 9 | 25 ± 10 | 66 ± 30 |

**Con más repeticiones la conclusión cambia: el oráculo no supera a D.** Dentro de distribución empatan (63 frente a 63), y con viñedos nuevos D es incluso mejor (63 frente a 54; 58 frente a 49 con ambos nuevos), aunque esas diferencias siguen dentro de la dispersión. Lo que sí se sostiene:

- **E depende de los datos que recibe**: si se le dan valores medios en lugar de los reales pierde 6–12 puntos. Pero eso no significa que hagan falta: D, que nunca los ha visto, aprende a conducir igual de bien sin ellos.
- **F iguala al oráculo** (65 frente a 63) deduciendo el vehículo, y **F-JEPA iguala a F**. Funciona como debe, pero no puede ser mejor que su profesor, y su profesor no es mejor que D.
- **En simulación, una política a ciegas bien entrenada con variedad (D) es tan buena como la que se adapta.** Coincide con lo que se ha publicado en robots con patas reales (Xie et al., 2021): la aleatorización a menudo basta. Es un resultado negativo, pero útil y publicable si se explica bien.

**Experimento 01: dinámica que el simulador "oficial" no tiene.** Se añadieron al simulador siete efectos que ningún entrenamiento ha visto: pendiente, deslizamiento de las ruedas, subviraje, holgura de la dirección, dirección más lenta a más velocidad, zona muerta del acelerador y retardo de las órdenes. El nivel 0 es el simulador normal, el 1 es el máximo previsto. Pregunta: ¿las políticas que se adaptan aguantan mejor lo inesperado?

| Paso | Nivel 0 | Nivel 0,5 | Nivel 1 | Pérdida |
|---|---|---|---|---|
| D | 63 ± 4 | 59 ± 5 | 55 ± 6 | **8 ± 3** |
| E | 63 ± 5 | 60 ± 6 | 54 ± 8 | 9 ± 4 |
| F | 65 ± 4 | 61 ± 3 | 54 ± 4 | 11 ± 3 |
| F-JEPA | 65 ± 5 | 61 ± 4 | 55 ± 4 | 11 ± 3 |
| F-JEPA entrenado con estos efectos | 64 ± 7 | 60 ± 4 | 54 ± 5 | 9 ± 2 |

<sub>Dentro de distribución, 10 repeticiones; el reajuste de la tabla siguiente se mide en estos escenarios más los de vehículos nuevos. Con vehículos nuevos el patrón es el mismo: pérdidas de 8 (D) a 14 (E) puntos.</sub>

- **Todos pierden lo mismo**, unos 10 puntos al máximo nivel. Adaptarse a los parámetros conocidos no protege de los desconocidos; D, otra vez, es el que menos pierde.
- **Entrenar al alumno con estos efectos no ayuda.** La razón está en el diseño: el alumno solo puede decirle al oráculo siete números (distancia entre ejes, giro máximo, retardos…), y con ellos no se puede describir "las ruedas patinan". Además, el oráculo nunca ha conducido con esos efectos, así que aunque se los dijeran no sabría compensarlos. **El cuello de botella es la política, no el estimador.**

**Reajuste sin etiquetas (la idea central de JEPA).** Se tomaron tres "vehículos reales" fijos y se dejó que F-JEPA condujera y se reajustara con lo que veía, sin que nadie le dijera los parámetros:

| "Vehículo real" | Antes | Después de 3 rondas | Repeticiones que mejoran |
|---|---|---|---|
| Holgura de dirección + retardo de órdenes | 43 ± 5 | 42 ± 5 | 2 de 10 |
| Deslizamiento + subviraje | 46 ± 7 | 46 ± 7 | 0 de 10 |
| Pendiente + zona muerta del acelerador | 56 ± 5 | 56 ± 6 | 2 de 10 |

- **El reajuste no cambia nada.** El error de predicción ya era casi cero antes de empezar, así que no hay nada que corregir. Y aunque el alumno "entendiera" el nuevo vehículo, se toparía con el mismo límite: solo puede comunicarlo con los siete números que el oráculo conoce.
- **Lo que sí muestra la tabla es cuánto daño hace cada efecto**: en estos escenarios (vehículos conocidos y nuevos) F-JEPA completa el 58 % sin perturbaciones. El retardo de las órdenes con holgura de dirección es lo peor (baja a 43), seguido del deslizamiento con subviraje (46). La pendiente con zona muerta apenas afecta (56). Esto dice qué hay que medir primero en el Twizy real.

**Qué se deduce para seguir.** Para que la adaptación (y JEPA) aporte algo, la política tiene que poder **usar directamente lo que el alumno aprende**, no traducirlo a siete parámetros fijos, y tiene que **haber conducido alguna vez con efectos así**. Es la variante original de RMA (el oráculo recibe un resumen aprendido en lugar de los parámetros), y la prueba más barata es entrenar D y E también con la dinámica no modelada.

### 4 de noviembre (noche): entrenar con la dinámica no modelada, y el oráculo con resumen aprendido

Se lanzaron las dos pruebas propuestas, con 10 repeticiones cada una:

- **D_pert y E_pert**: D y E entrenados con la dinámica no modelada (nivel 0,5). E_pert sigue recibiendo solo los 7 parámetros conocidos; las perturbaciones no las ve.
- **E_lat, F_lat y F_lat-JEPA** (RMA original): el oráculo E_lat recibe los 7 parámetros y también los 7 valores de la dinámica no modelada, pero resumidos por una pequeña red en 8 números que se aprenden junto con la política. Sus alumnos estiman ese resumen a partir del historial, con la geometría del mapa, así que podrían transmitir cosas como "patina" que no caben en los 7 parámetros.

**El examen normal** (sin perturbaciones), 10 repeticiones:

| Paso | Dentro de distr. | OOD geometría | OOD dinámica | OOD ambas | Frontera | Nominal + ruido |
|---|---|---|---|---|---|---|
| D | 63 ± 4 | 63 ± 11 | 50 ± 8 | 58 ± 12 | 39 ± 12 | 76 ± 23 |
| E | 63 ± 5 | 54 ± 14 | 51 ± 5 | 49 ± 9 | 32 ± 16 | 70 ± 25 |
| D_pert | 58 ± 5 | 62 ± 15 | 45 ± 7 | 56 ± 11 | 34 ± 15 | 71 ± 24 |
| **E_pert** | **64 ± 8** | 53 ± 22 | **55 ± 8** | 52 ± 16 | **46 ± 8** | **82 ± 18** |
| E_lat | 51 ± 6 | 49 ± 7 | 39 ± 5 | 48 ± 7 | 28 ± 9 | 68 ± 19 |
| F_lat (mapa) | 53 ± 5 | 51 ± 9 | 39 ± 5 | 50 ± 7 | 35 ± 8 | 72 ± 21 |
| F_lat-JEPA (mapa) | 51 ± 7 | 48 ± 7 | 42 ± 7 | 46 ± 7 | 33 ± 9 | 60 ± 29 |

**Con la dinámica no modelada** (experimento 01, % de éxito, media de 10 repeticiones):

| Paso | Nivel 0 | Nivel 1 | Pérdida | Nivel 0 (veh. nuevos) | Nivel 1 (veh. nuevos) | Pérdida |
|---|---|---|---|---|---|---|
| D | 63 | 55 | 8 | 50 | 42 | 8 |
| E | 63 | 54 | 9 | 51 | 36 | 14 |
| D_pert | 58 | 54 | **4** | 45 | 39 | 6 |
| **E_pert** | **64** | **58** | 5 | **55** | **46** | 9 |
| E_lat | 51 | 45 | 6 | 39 | 31 | 7 |
| F_lat | 53 | 47 | 7 | 39 | 35 | 4 |

**Qué significa:**

- **Entrenar con perturbaciones sirve al oráculo, no a la política a ciegas.** E_pert no pierde nada en el examen normal y gana donde más costaba: +14 puntos en la frontera de lo posible (p = 0,03) y, con la dinámica no modelada al máximo, +10 con vehículos nuevos (46 frente a 36). D_pert, en cambio, se vuelve más estable (solo pierde 4 puntos con perturbaciones) a costa de rendir 4–5 puntos menos en todo lo demás: lo que gana por un lado lo pierde por el otro.
- **Por primera vez saber cómo es el vehículo vale algo de verdad.** Entrenados en las mismas condiciones, E_pert supera a D_pert en 10 puntos con vehículos nuevos (p = 0,01) y en 12 en la frontera (p = 0,04). Sin perturbaciones, D y E empataban. Explicación probable: cuando el vehículo es más imprevisible, una política a ciegas tiene que conducir con prudencia para todos los casos, y la que conoce el vehículo puede ajustarse a cada uno. **Es justo el margen que el paso F podría recuperar.**
- **El oráculo con resumen aprendido (E_lat) salió peor que E** (51 frente a 63, p < 0,001), incluso en las 6 repeticiones que completaron el currículo (las otras 4 se quedaron entre el 80 y el 95 %). Sus alumnos lo igualan, como siempre, pero no pueden superarlo, y el reajuste sin etiquetas sigue sin cambiar nada (±1 punto en las tres perturbaciones). Causa probable, a comprobar: la red que resume los parámetros la comparten la política y el crítico (el que estima cuánta recompensa queda), y los errores del crítico, mucho mayores, dominan su aprendizaje y estropean el resumen.

**Conclusión de esta ronda.** El camino prometedor no es cambiar la forma de pasar la información (E_lat), sino **el alumno de E_pert**: E_pert es el mejor modelo hasta ahora y supera claramente a D_pert. Si un alumno que deduce el vehículo del historial recupera esa ventaja, el paso F tendrá un resultado positivo que defender.

### 5 de noviembre: el alumno de E_pert, y el oráculo con resumen corregido

Se lanzaron las dos pruebas de la ronda anterior, con 10 repeticiones cada una:

- **F_pert y F_pert-JEPA**: alumnos del oráculo E_pert, entrenados también con la dinámica no modelada (nivel 0,5). Como siempre, el alumno no recibe los parámetros del vehículo: los deduce de las últimas maniobras.
- **E_lat_sep** (E_lat corregido) y sus alumnos: la política y el crítico tienen ahora cada uno su propia red que resume los parámetros.

**El examen normal** (sin perturbaciones), 10 repeticiones; los alumnos con la geometría del mapa:

| Paso | Dentro de distr. | OOD geometría | OOD dinámica | OOD ambas | Frontera | Nominal + ruido |
|---|---|---|---|---|---|---|
| D (a ciegas) | 63 ± 4 | 63 ± 11 | 50 ± 8 | 58 ± 12 | 39 ± 12 | 76 ± 23 |
| D_pert (a ciegas) | 58 ± 5 | 62 ± 15 | 45 ± 7 | 56 ± 11 | 34 ± 15 | 71 ± 24 |
| E_pert (oráculo) | 64 ± 8 | 53 ± 22 | 55 ± 8 | 52 ± 16 | 46 ± 8 | 82 ± 18 |
| **F_pert** | **65 ± 9** | 55 ± 22 | **56 ± 9** | 51 ± 18 | **45 ± 13** | **87 ± 10** |
| **F_pert-JEPA** | **65 ± 9** | 56 ± 21 | **55 ± 9** | 49 ± 18 | **48 ± 11** | **82 ± 17** |
| E_lat_sep (oráculo) | 46 ± 18 | 41 ± 20 | 39 ± 16 | 43 ± 18 | 21 ± 16 | 46 ± 31 |
| F_lat_sep | 51 ± 17 | 44 ± 21 | 41 ± 16 | 44 ± 21 | 26 ± 17 | 50 ± 19 |

**Con la dinámica no modelada al máximo** (nivel 1, experimento 01):

| Paso | Dentro de distr. | Vehículos nuevos |
|---|---|---|
| D | 55 | 42 |
| D_pert | 54 | 39 |
| E_pert (oráculo) | 58 | 46 |
| **F_pert** | **60** | **46** |
| **F_pert-JEPA** | **61** | **46** |

**Qué significa:**

- **El paso F tiene por fin un resultado positivo.** F_pert, que no conoce el vehículo y lo deduce de cómo ha respondido en los últimos segundos, **rinde igual que el oráculo E_pert** en todas las situaciones (diferencias de ±2 puntos, ninguna significativa). Recupera así la ventaja que E_pert sacaba a la política a ciegas entrenada en las mismas condiciones (D_pert): +11 puntos con vehículos nuevos (p = 0,01) y, con la variante JEPA, +14 en la frontera de lo posible (p = 0,03). Con las perturbaciones al máximo, F_pert completa el 60 % dentro de distribución, frente al 54 % de D_pert (p = 0,01) y al 55 % del D original (p = 0,04).
- **Qué lo ha hecho posible: entrenar con perturbaciones.** El alumno es casi el mismo que F; lo que cambia es el profesor. Sin perturbaciones, conocer el vehículo no ayudaba (D y E empataban) y por tanto el alumno no tenía nada que recuperar. Con un vehículo más imprevisible, adaptarse a cada uno sí compensa, y el alumno aprende a hacerlo desde el historial.
- **Límite que sigue en pie:** sin el mapa (geometría a ciegas), F_pert pierde 20–30 puntos cuando el viñedo es nuevo, igual que los alumnos anteriores. El alumno necesita conocer la geometría para deducir bien el vehículo. En la práctica no es un problema, porque el Twizy dispone del mapa del viñedo.
- **JEPA no añade nada medible.** F_pert-JEPA empata con F_pert, y el reajuste sin etiquetas sigue dejando el éxito igual (0 ± 1 punto en las tres perturbaciones). Esto confirma lo visto con F y F_lat: con este simulador, ese reajuste no aporta.
- **Separar las redes no arregla E_lat; lo vuelve inestable.** E_lat_sep tiene repeticiones tan buenas como E (62–66 % en tres de ellas), pero otras se hunden (10 %, 26 %) y la media baja a 46 %. El oráculo con resumen aprendido es difícil de entrenar con este presupuesto y no aporta frente a pasar los parámetros directamente. Se descarta esta línea.

**Conclusión.** La combinación que funciona es **entrenar con dinámica no modelada + oráculo con los parámetros (E_pert) + alumno que los deduce del historial con el mapa (F_pert)**. Es el mejor modelo del estudio y el candidato para el Twizy real.

### 5 de noviembre (tarde): conducción suave, comparación clásica y un JEPA rediseñado

Se prepararon tres líneas de trabajo. Esta sección recoge lo que ya se ha comprobado en local; los entrenamientos están en marcha en el CESGA.

**1. Conducción más suave y menos cambios de marcha.**
- **La penalización por brusquedad no pesaba nada.** Mide el cambio de las órdenes entre pasos y su peso (0,005) era cien veces menor que el premio por avanzar.
- **Los cambios de marcha de más no son oscilaciones rápidas.** En el 68 % de los éxitos F_pert usa exactamente los tramos que calcula el planificador. Cuando usa más, son maniobras de corrección completas (retroceder y enderezar), separadas al menos 3,8 s. Un tiempo mínimo por marcha no las evitaría; hace falta encarecerlas.
- **Cambios en el simulador:**
  - nuevo tiempo mínimo en cada marcha (2 s), como regla de seguridad;
  - dos variantes de E_pert con más coste por cambio de marcha (×3 y ×5) y más penalización por brusquedad (×100 y ×400);
  - cada una con su alumno.

**2. Solución clásica de comparación: Hybrid A* + seguidor de trayectoria con marcha atrás.** La primera versión chocaba casi siempre.
- **Por qué chocaba:**
  - el planificador da caminos que pasan a 4–8 cm de las filas;
  - salta del volante a tope a un lado al tope del otro cada 40 cm;
  - con el retardo de la dirección, cualquier error de seguimiento acaba en choque.
- **Cómo se corrigió**, con técnicas habituales en vehículos reales:
  - planificar con un margen de seguridad;
  - penalizar los cambios de volante;
  - un controlador que anticipa el retardo de la dirección y frena mientras las ruedas no han girado;
  - replanificar si se aleja del camino.
- **Ajuste sin tocar el examen:** se ajustó en 40 escenarios de entrenamiento, para no ajustarlo al examen. Completa el 70 % (28 de 40).

**3. Estimador clásico de los parámetros.** Una alternativa sin aprendizaje al alumno F: deduce los retardos, la batalla y el giro máximo por mínimos cuadrados, observando cómo responden la velocidad y el volante a las órdenes. Primera prueba con 30 escenarios:

| | Error al estimar el vehículo (0 = exacto, 1 = todo el rango) | Éxito |
|---|---|---|
| **Vehículo normal:** estimador clásico | **0,00–0,04** | 16 / 30 |
| **Vehículo normal:** alumno F_pert | 0,02–0,22 | 20 / 30 |
| **Con holgura y retardo:** estimador clásico | 0,09–1,30 | 13 / 30 |
| **Con holgura y retardo:** alumno F_pert | 0,03–0,20 | 16 / 30 |

- **Con un vehículo que se comporta como el modelo, el estimador clásico es casi exacto;** en cuanto hay efectos no modelados se equivoca mucho, mientras que el alumno aguanta.
- **Estimar mejor no se traduce en conducir mejor:** con el vehículo normal el alumno, menos preciso, completa más maniobras. Encaja con que sin perturbaciones el oráculo no superaba a D.

**4. Por qué JEPA no aportaba, y un JEPA rediseñado (experimento 08).** Se midió el error de predicción de F_pert-JEPA con distintos vehículos:

| "Vehículo real" | Error de predicción de JEPA |
|---|---|
| Normal | 0,009 |
| Holgura + retardo | 0,020 |
| Deslizamiento + subviraje | **0,009** |
| Pendiente + zona muerta | 0,014 |

**JEPA no notaba que las ruedas patinan.** Predecía igual de bien con y sin deslizamiento, así que el reajuste no tenía nada que corregir. Se encontraron tres fallos de diseño:

1. **Predecía lo que ya veía:** la ventana que debía predecir compartía el 75 % de sus pasos con el historial de entrada.
2. **Nada lo obligaba a fijarse en la dinámica:** JEPA aprende lo fácil de predecir, y el deslizamiento no lo es.
3. **El reajuste no tocaba la estimación:** cambiaba también el predictor, que podía absorber la diferencia sin tocar los números que recibe el oráculo.

**JEPA v2 corrige los tres:**
- predice solo los 8 pasos siguientes;
- los predice únicamente a partir de su estimación del vehículo, así que bajar el error obliga a corregir esa estimación;
- en el reajuste solo cambia el codificador del historial.

Además hay un oráculo nuevo, **E_full**, que conoce también la dinámica no modelada (deslizamiento, holgura, retardo…). Así el alumno tiene cómo comunicar lo que detecte.

El protocolo y el criterio de éxito se fijaron antes de ver resultados, en el README del experimento 08. Si JEPA v2 no mejora, se informará como resultado negativo.

**En marcha en el CESGA** (10 repeticiones de cada uno):
- las variantes suaves de E_pert y sus alumnos;
- E_full con sus alumnos RMA y JEPA v2;
- el alumno JEPA v2 de E_pert;
- el reajuste sin etiquetas de ambos;
- el estimador clásico frente a F_pert;
- la solución clásica en el examen completo, con y sin perturbaciones.

### 8 de noviembre: resultados de la conducción suave, la solución clásica y tres intentos más con JEPA

Han terminado casi todos los trabajos del CESGA (10 repeticiones de cada uno). En todas las tablas, "éxito" es el porcentaje de maniobras completadas sobre los escenarios posibles del examen (los 300 mezclados), media de las 10 repeticiones. Una diferencia se considera real si p < 0,05.

**1. Conducción más suave: ahora aprenden todas las repeticiones, con menos cambios de marcha y algo más rápido.**

En el primer intento, muchas repeticiones se atascaban al aprender el primer cambio de marcha. Se corrigió partiendo de la política E_pert ya entrenada y reajustándola con los nuevos costes, en vez de empezar de cero. Ahora aprenden las 10 de 10.

| Modelo | Éxito | Tramos por maniobra | Tiempo (s) |
|---|---|---|---|
| F_pert (referencia) | 58 % | 2,49 | 22,3 |
| F_pert suave (cambio de marcha ×3) | **62 %** | 2,33 | 22,0 |
| F_pert más suave (cambio de marcha ×5) | 56 % | **2,26** (p = 0,015) | **21,5** (p = 0,004) |
| E_pert (oráculo, referencia) | 57 % | 2,49 | 22,5 |
| E_pert suave | 60 % | 2,33 | 22,0 |
| E_pert más suave | 55 % | **2,29** (p = 0,035) | **21,4** (p < 0,001) |

- **La variante fuerte hace un 9 % menos de tramos y tarda 1 s menos, sin perder éxito.** La suave completa 4 puntos más que F_pert, pero no es significativo.
- **La velocidad es más suave** (menos tirones, p = 0,01–0,03).
- **El volante, no:** los cambios de volante entre pasos siguen iguales (1,4–1,6° por paso). Penalizar la brusquedad no basta; haría falta suavizar la orden de volante dentro de la propia política (por ejemplo, que decida cuánto cambiar el volante y no su posición).
- **Coste:** con la variante fuerte, el régimen "nominal + ruido" baja de 87 % a 66 % (p = 0,018). En algunos casos ajustados ahorrar un tramo sale caro.

**2. La solución clásica gana en un vehículo que se comporta como el modelo; con perturbaciones, gana el aprendizaje.**

| | Éxito sin perturbaciones | Con perturbaciones medias | Con perturbaciones máximas | Tiempo (s) | Brusquedad del volante |
|---|---|---|---|---|---|
| Clásica, conociendo el vehículo exacto | **66 %** | 57 % | 43 % | 28,1 | **0,97** |
| Clásica, suponiendo el vehículo medio | 55 % | 47 % | 34 % | 28,3 | 1,03 |
| F_pert (aprendizaje, deduce el vehículo) | 58 % | **58 %** | **53 %** | **22,3** | 1,56 |

- **Sin perturbaciones, la clásica con el vehículo exacto completa 8 puntos más que F_pert** (p = 0,05). Es más lenta (28 s frente a 22 s) y más suave. Hay que contarlo así en el TFM.
- **Con perturbaciones medias empatan; con las máximas, F_pert gana por 10 puntos** (53 % frente a 43 %, p = 0,008), aunque la clásica conozca los parámetros exactos del vehículo.
- **Frente a la clásica con el vehículo medio**, que es la comparación justa porque ninguna de las dos lo conoce:
  - sin perturbaciones empatan (58 % frente a 55 %);
  - con perturbaciones medias F_pert le saca 11 puntos (p = 0,010);
  - con las máximas, 20 (p < 0,001).
- **Por qué:** la solución clásica planifica con un modelo del vehículo y sigue el camino. En cuanto el vehículo patina, tiene holgura o retrasa sus respuestas, el seguimiento falla. La política aprendida, entrenada con esos efectos, los tolera. Además gana en los casos límite (45 % frente a 35 %), en "nominal + ruido" (87 % frente a 50 %) y en tiempo.

**3. A-RMA (reajustar la política del oráculo con las estimaciones del alumno): igual que F_pert.**

E_pert se reajustó durante 3 millones de pasos recibiendo, en vez del vehículo real, lo que deduce el alumno F_pert. La idea era que aprendiera a desconfiar de sus errores. Completa lo mismo que F_pert en los tres niveles (diferencias de ±0,5 puntos).

**4. El oráculo E_full (que conoce también la dinámica no modelada) no mejora a E_pert, y con perturbaciones rinde algo peor.** Sus alumnos tampoco mejoran. La repetición 0 de E_full no aprendió bien (28 % en el régimen conocido).

**Resumen de todos los modelos con dinámica no modelada** (éxito, 10 repeticiones):

| Modelo | Sin perturbaciones | Medias | Máximas |
|---|---|---|---|
| **F_pert** (alumno, deduce el vehículo) | 58 % | 58 % | 53 % |
| E_pert (oráculo, conoce el vehículo) | 57 % | 58 % | 54 % |
| A-RMA | 59 % | 58 % | 53 % |
| F_pert con JEPA v2 | 57 % | 58 % | 53 % |
| E_pert con el estimador clásico por mínimos cuadrados | 54 % | 50 % | 45 % |
| E_full (oráculo, conoce también lo no modelado) | 56 % | 53 % | 46 % |
| F_full / F_full con JEPA v2 | 56 % / 54 % | 53 % / 53 % | 49 % / 49 % |
| Clásica, vehículo exacto | 66 % | 57 % | 43 % |
| Clásica, vehículo medio | 55 % | 47 % | 34 % |

- **El estimador por mínimos cuadrados queda 8 puntos por debajo del alumno con perturbaciones** (p = 0,07–0,10). Confirma la primera prueba: casi exacto con un vehículo ideal, pero se equivoca con holgura y retardos.
- **Darle al oráculo más información** (E_full) **no ayuda, e incluso empeora un poco con perturbaciones** (no significativo). Más entradas hacen el aprendizaje más difícil sin aportar nada útil para la política.

**5. JEPA v2 reajustando la red sin etiquetas: tampoco funciona.** Con las tres perturbaciones del experimento 01, ni el éxito ni el error de la estimación cambian (diferencias de ±0,5 puntos). Según el criterio fijado de antemano, **es un resultado negativo**.

**6. Por qué falla, y una forma que sí funciona: identificar el vehículo mientras conduce.**

- **Por qué falla reajustar la red:** cambiar los pesos del codificador baja el error de predicción, pero empeora la estimación. Hay muchas formas de predecir bien que no pasan por acertar con el vehículo.
- **Lo que sí funciona: buscar directamente los 14 números.** En vez de cambiar la red, se buscan directamente los 14 números que describen el vehículo: los que mejor explican lo que se ha visto. Es lo que en control clásico se llama "análisis por síntesis". Con 10 s de conducción:

| Método (sin etiquetas salvo el alumno) | Error al estimar el vehículo | Error en la dinámica no modelada |
|---|---|---|
| No saber nada (centro del rango) | 0,229 | 0,357 |
| Alumno F_full (entrenado con etiquetas) | **0,112** | **0,158** |
| Buscando los números con una red que predice el **movimiento real** | **0,114** | 0,175 |
| Buscando los números con JEPA v2 | 0,130 | 0,215 |

- **Predecir el movimiento real identifica el vehículo casi tan bien como el alumno, sin ninguna etiqueta.** Predecir el resumen abstracto de JEPA también identifica, aunque peor.
- **Aplicado mientras conduce:** cada segundo se refina la estimación del alumno con los últimos 10 s. Resultado en las 5 situaciones (sin perturbaciones, perturbaciones máximas y las tres del experimento 01):

| Situación | Error del vehículo: alumno → alumno + identificación | Éxito: alumno → alumno + identificación |
|---|---|---|
| Sin perturbaciones | 0,145 → **0,105** | 59 % → 60 % |
| Perturbaciones máximas | 0,166 → **0,131** | 52 % → 50 % |
| Holgura + retardo | 0,162 → **0,120** | 48 % → 47 % |
| Deslizamiento + subviraje | 0,183 → **0,157** | 49 % → 48 % |
| Pendiente + zona muerta | 0,159 → **0,116** | 59 % → 60 % |

(Red de movimiento real. Con JEPA v2 la mejora es algo menor: entre un 13 % y un 22 % menos de error.)

- **La estimación mejora en todas las situaciones y repeticiones:** entre un 14 % y un 28 % menos de error (p < 0,001). También mejora la dinámica no modelada. **Es el primer resultado positivo de adaptación sin etiquetas del trabajo.**
- **Pero el éxito no cambia.** Encaja con lo que ya se vio: E_full no supera a E_pert y A-RMA no supera a F_pert. Con la precisión del alumno, la política ya tiene lo que necesita, o la parte que falta no se puede arreglar estimando mejor.
- **Por qué: el alumno ya está en el techo.** Se examinó el oráculo E_pert dándole el vehículo medio en lugar del real:

| Oráculo E_pert recibe… | Éxito | Vehículos nuevos | Viñedo y vehículo nuevos |
|---|---|---|---|
| El vehículo real | **57 %** | **55 %** | **52 %** |
| El vehículo medio | 47 % (p < 0,001) | 41 % | 39 % |

- **Conocer el vehículo vale unos 10 puntos.** Pero el alumno F_pert, que solo lo deduce del historial, ya completa el 58 %, lo mismo que el oráculo con el vehículo exacto. Ya recupera todo lo que vale esa información, así que **estimar mejor no puede añadir nada**.
- **Para subir hay que mejorar la política, no la estimación.** Por ejemplo, conducir mejor cuando ya conoce el vehículo, que es donde la solución clásica le saca ventaja.

**7. JEPA como alarma de "algo va mal" (experimento 02): no sirve como alarma de seguridad.**

Se mide con el AUC: 0,5 es acertar al azar y 1 es acertar siempre.

| Qué debe detectar | AUC |
|---|---|
| Un choque, con 1 s de antelación | 0,53 (igual que el azar) |
| Que hay dinámica no modelada | 0,56 |
| Que el escenario es imposible | **0,71** |

Usada para abortar la maniobra:
- con un umbral que casi no da falsas alarmas (3 %), reconoce el 9 % de los escenarios imposibles, frente al 6 % sin alarma;
- con uno más sensible reconoce el 23 %, pero aborta sin motivo el 16 % de las maniobras posibles.

Siguiente idea: usar como alarma el error de la red que predice el movimiento real. Esa red distingue el vehículo verdadero del medio con un margen de 25 veces.

### 9 de noviembre: volante más suave cambiando la orden, y un oráculo mejor

Con lo aprendido el día 8, el trabajo sigue en tres líneas:
- **subir el techo:** el oráculo, del que depende todo lo demás;
- **una alarma** basada en predecir el movimiento real;
- **un volante más suave.**

**1. Volante por velocidad de giro: la mitad de brusco, pero pierde en los casos límite.**

Hasta ahora la política decidía en cada paso **dónde** poner el volante y podía saltar de un tope al otro en una décima de segundo. Penalizarlo no bastó (día 8). Ahora decide **cuánto mueve** el volante, con un máximo de grados por segundo: si no hace nada, el volante se queda donde está. Se entrenó E_pert así desde cero (10 repeticiones), con dos límites:

| Oráculo E_pert | Éxito | Brusquedad del volante (grados por paso) | Casos límite | Tramos |
|---|---|---|---|---|
| Orden de posición (original) | 57 % | 1,41 | 46 % | 2,49 |
| Velocidad, máximo 60°/s | 54 % | 1,04 | 35 % (p = 0,011) | **2,28** (p = 0,021) |
| Velocidad, máximo 30°/s | 55 % | **0,74** (p = 0,002) | 31 % (p = 0,007) | 2,33 |
| *Solución clásica (referencia)* | *66 %* | *0,97* | *35 %* | *1,94* |

- **Con 30°/s el volante es la mitad de brusco** y más suave que el de la solución clásica. El éxito total apenas baja (2 puntos, no significativo), y varía menos entre repeticiones.
- **El coste está en los casos límite** (de 46 % a 31 %). En las cabeceras más estrechas hay que girar el volante de tope a tope muy rápido, y con el límite no da tiempo.
- **Para el vehículo real** es la opción natural. Un actuador de dirección no puede girar a velocidad infinita, y conviene que la política lo sepa al entrenar. Queda por decidir el límite con el dato real del Twizy (pregunta pendiente para el CAR).

**2. Un oráculo mejor: ni entrenar más ni una red más grande suben el techo.** El oráculo es el techo de su alumno, y E_pert seguía mejorando al terminar el entrenamiento: solo entrenó unos 5 millones de pasos con la maniobra completa. Se probaron dos variantes (10 repeticiones):

| Oráculo | Éxito | Casos límite | Brusquedad del volante |
|---|---|---|---|
| E_pert (referencia) | 57 ± 12 % | 46 % | 1,41 |
| E_pert suave (día 8) | 60 ± 10 % | 44 % | 1,41 |
| **E_pert_largo:** el suave, 12 millones de pasos más | 57 ± 4 % | 39 % | 1,32 |
| **E_pert_grande:** red 4 veces más ancha, 20 millones de pasos | **46 ± 12 %** (p = 0,05) | 27 % | 3,23 |

- **Entrenar más no sube la media, pero la hace más fiable:** todas las repeticiones quedan entre el 52 % y el 63 %, frente a 41–72 % antes.
- **La red grande sale peor:** 11 puntos menos y un volante el doble de brusco. Con más neuronas, PPO tiene más libertad para aprender órdenes bruscas, y el presupuesto de pasos no basta para refinarla.
- **No se entrenan sus alumnos:** si el oráculo no mejora, el alumno, que ya lo iguala, tampoco puede mejorar.

**Lo que sí apunta a un camino: la política aprendida y la clásica fallan en escenarios distintos.**
- En 44 escenarios la clásica acierta y E_pert falla; en 37 es al revés.
- **Si en cada escenario se usara la que acierta, se completaría el 80 %**, frente al 57 % y el 66 % de cada una por separado.
- E_pert falla sobre todo cuando hay que cruzar muchas calles y la cabecera es más estrecha. La clásica falla en los casos límite y con dinámica no modelada.
- Esto sugiere una **solución híbrida**: el planificador clásico da el camino, y la política aprendida corrige el seguimiento donde el modelo no acierta.

**3. Alarma por predicción del movimiento real: detecta muy bien que el vehículo no se comporta como el modelo, pero no avisa de los choques.** Con la estimación del vehículo que hace el alumno, la red del experimento 08 predice cómo debería moverse el vehículo en el próximo segundo según el modelo nominal. Lo compara con lo que de verdad hace. Se midió sobre las mismas maniobras que la alarma JEPA (10 repeticiones):

| Qué debe detectar (AUC: 0,5 = azar, 1 = perfecto) | Alarma JEPA | Alarma de movimiento real |
|---|---|---|
| Un choque, con 1 s de antelación | 0,53 | 0,50 |
| Que hay dinámica no modelada | 0,56 | **0,84** |
| …en solo los 2 primeros segundos | — | **0,86** |
| Que el escenario es imposible | **0,71** | 0,50 |

- **Detecta la dinámica no modelada casi de inmediato** (en 2 s). La alarma JEPA apenas la distinguía.
- **Pero no avisa de los choques ni de los escenarios imposibles.** Tiene sentido: un choque por una mala decisión no hace que el vehículo se mueva distinto de lo previsto hasta que ya ha chocado.
- **No sirve como alarma para abortar, sino para reaccionar:** por ejemplo, avisar al operador de que el vehículo no se comporta como debería (rueda que patina, holgura en la dirección) o activar la identificación mientras conduce. Por eso no se probó la acción de abortar con ella.

### 9 de noviembre (tarde): solución híbrida clásica + aprendida (experimento 09)

La idea es aprovechar que la política aprendida y la clásica aciertan en escenarios distintos. **De dónde fallan sale el diseño:**
- La clásica falla:
  - por choque, 43 veces;
  - por quedarse atascada o sin camino, 27;
  - por salirse de la cabecera, 21.
- En los escenarios donde la clásica choca, la política aprendida acierta la mitad de las veces, **pero empezando desde el principio**. Tomar el control a mitad de maniobra solo rescata parte de esos casos. Para acercarse al 80 % hay que **decidir al empezar** quién conduce.

Se construye en tres piezas, de la más barata a la más ambiciosa:

1. **Relevo, sin entrenar.** Conduce la clásica y pasa el control a la aprendida, sin vuelta atrás, si:
   - no encuentra camino;
   - lleva 6 s sin moverse;
   - se aleja del camino tras replanificar 3 veces;
   - en la versión con alarma, la alarma de movimiento real detecta que el vehículo no se comporta como el modelo.

   El umbral de la alarma se eligió para tener un 4 % de falsas alarmas. El protocolo y el criterio se fijaron antes de examinar (README del experimento 09): mejora si supera a sus dos piezas por separado. Resultados (maniobras posibles completadas, 10 repeticiones; entre paréntesis, la clásica sola y la aprendida sola):

   | Versión | Sin perturbaciones | Perturbaciones medias | Perturbaciones máximas |
   |---|---|---|---|
   | **Oráculo** (clásica con el vehículo real + E_pert) | **70 %** (66 / 57) | **65 %** (57 / 58) | 54 % (43 / 54) |
   | **Desplegable** (clásica con el vehículo medio + F_pert) | 63 % (55 / 58) | 60 % (47 / 58) | 52 % (34 / 53) |
   | **Desplegable con alarma** | 63 % (55 / 58) | 60 % (47 / 58) | 55 % (34 / 53) |

   - **El relevo del oráculo cumple el criterio** sin perturbaciones y con las medias: supera a las dos piezas (p ≤ 0,04). Con las máximas iguala a la aprendida.
   - **Las versiones desplegables ganan con claridad a la clásica**, hasta 21 puntos con perturbaciones máximas, **pero no a F_pert** (diferencias de 2–5 puntos, no significativas). Eso sí, son mucho más regulares: la peor repetición completa el 45–59 %, frente al 34–38 % de la peor de F_pert.
   - **El disparador que más actúa es "atascado"** (31–51 % de los episodios): el clásico termina su plan sin llegar a la tolerancia, o se queda parado, y la aprendida lo rescata en el 62–76 % de esos casos. Cuando no encuentra camino, la aprendida casi nunca lo consigue (0–16 %): suelen ser escenarios muy difíciles.
   - **La alarma no aporta:** salta en el 32–61 % de los episodios (la dinámica no modelada está siempre presente en el examen) y la aprendida rescata la mitad. El resultado es igual que sin ella.
   - Lejos del 80 % que se alcanzaría eligiendo siempre la que acierta: el relevo llega tarde a los choques, que es donde la aprendida acierta empezando desde el principio.

2. **Selector al empezar.** Decide quién conduce a partir del viñedo, del vehículo (solo en la versión oráculo, que lo conoce) y del primer plan del clásico: con qué margen encontró camino, cuántos tramos y qué longitud. Se entrena con 400 escenarios de la biblioteca de entrenamiento, nunca con los del examen. Si no elige la aprendida, conduce el relevo.
   - Primera prueba, comparando con la clásica sola: con validación cruzada, el selector completaría un 75 % en la biblioteca, frente al 71 % de la mejor pieza. Mejora poco: con estos datos es difícil prever quién acertará.
   - Se corrigieron dos cosas antes del examen: el selector debe compararse con el relevo, que es lo que conduce si no elige la aprendida, y debe usar el plan inicial, no el final tras replanificar.
   - Con los datos del relevo, la mejora prevista casi desaparece: 75,6 % frente al 75,1 % del relevo en la versión oráculo, y 73,0 % frente a 72,0 % en la desplegable. El selector solo elige la aprendida en el 14–22 % de los escenarios.
   - **Examen: igual que el relevo, no cumple el criterio.** Oráculo: 70,6 / 64,6 / 54,4 % frente a 70,4 / 65,1 / 54,1 % del relevo (p ≥ 0,7). Desplegable: 61,1 / 58,8 % frente a 63,2 / 60,0 % (p ≥ 0,24). Con el viñedo, el vehículo y el plan inicial no se puede prever quién acertará.
3. **RL residual *(descartado por ahora)*.** El seguidor clásico calcula su orden en cada paso. Una política ve esa orden y los errores de seguimiento, y aprende una **corrección**: con corrección cero conduce exactamente el clásico, así que el aprendizaje parte de su 66 %.
   - El camino guía de la biblioteca no tiene margen de seguridad: seguido por el clásico, solo completa 10 de 40.
   - Por eso se precalculan para toda la biblioteca los mismos planes con margen que usa la clásica en el examen. Con ellos completa 8 de 11, en línea con su 70 %.
   - **Primer intento (E_res), peor que la clásica sola:** 56,6 / 47,6 / 39,7 % sin perturbaciones, con las medias y con las máximas, frente a 66 / 57 / 43 % de la clásica (p < 0,01 en las dos primeras).
   - **Causa:** al entrenar, el seguidor no replanificaba cuando se desviaba; solo volvía a buscar su sitio en el plan. Así, la orden base con la que aprendió era mucho peor que la del examen: con corrección cero completa el 40 % frente al 57 % de la clásica con perturbaciones medias, y el 55 % frente al 80 % sin ellas (40 escenarios de la biblioteca). La política aprendió a corregir a un conductor distinto del que encuentra en el examen.
   - **Segundo intento (E_res2), cancelado por coste.** Si el seguidor replanifica con Hybrid A* también al entrenar, como en el examen, la orden base ya iguala a la clásica (80 % y 65 %). Pero entrenar así es inviable: en 2 h 20 min avanzó 49 000 pasos de 10 millones (harían falta semanas). Durante el aprendizaje la política se desvía a menudo y cada replanificación cuesta segundos.

### 10 de noviembre: modelo del mundo aprendido (experimento 04)

> **En breve:** el modelo prevé muy bien los choques (AUC 0,94 a 1 s), pero ni el escudo ni la planificación con él mejoran a F_pert. *(Con umbrales bien escalados el escudo tampoco ayuda; como alarma de parada sí funciona: ver 11 de noviembre.)*

**La idea.** Un modelo que imagina qué pasará si el vehículo hace ciertas maniobras: no reproduce la imagen del viñedo, sino un resumen interno de la situación que avanza con cada orden. De ese resumen salen dos predicciones: **si va a chocar** y **cuánto le falta para llegar**. Usa la geometría del mapa y el historial del vehículo, no su ficha real, así que se podría desplegar.

Se prueba para dos cosas:
1. **Escudo:** F_pert conduce; antes de ejecutar cada orden, el modelo imagina el segundo siguiente. Si prevé choque, se elige una orden parecida pero más segura.
2. **Planificación sin política (MPPI):** en cada paso se imaginan cientos de secuencias de órdenes y se ejecuta la primera de la mejor. Es lo más ambicioso y, probablemente, no llegue al objetivo con tanta precisión.

**Por qué.** Las alarmas del experimento 02 no prevén choques (aciertan como el azar). Aquí el riesgo de choque se aprende directamente, teniendo en cuenta qué orden se va a dar.

**Qué se corrigió del código del 4 de noviembre**, que nunca se había ejecutado:
- Al cortar los datos en tramos se descartaban justo los pasos en que acaba el episodio. Los choques siempre acaban el episodio, así que el modelo no habría visto ni uno.
- Se pasa a E_pert y F_pert, con perturbaciones de todos los niveles del examen.
- Se guarda solo lo imprescindible de cada paso y el historial se reconstruye: 20 veces menos datos. Comprobado: la reconstrucción coincide exactamente con lo que ve la política.

**Protocolo** (fijado antes de examinar; README del experimento 04):
- Datos: 4 millones de pasos con E_pert y F_pert conduciendo con distintos niveles de ruido, en la biblioteca de entrenamiento.
- El modelo **prevé choques** si acierta "choca en el próximo segundo" con un AUC ≥ 0,75 en episodios que no vio.
- El umbral del escudo se elige con la biblioteca de entrenamiento, nunca con el examen.
- El escudo **mejora** si sube el éxito de F_pert en algún nivel sin empeorar en ninguno.
- MPPI es exploratorio: se mide también el tiempo por paso.

**Resultados.**
- **El modelo prevé los choques.** En episodios que no vio, acierta "choca en el próximo segundo" con un AUC de 0,94: cumple el criterio (≥ 0,75), y las alarmas del experimento 02 se quedaban en 0,50–0,53. Además predice dónde estará el vehículo dentro de 1 s con 4,4 cm y 1,8° de error.
- **Pero el escudo no ayuda** (calibración en 400 escenarios de la biblioteca de entrenamiento, perturbaciones medias, 3 repeticiones de F_pert):

  | Umbral de riesgo | Maniobras completadas | Choques | Pasos intervenidos por episodio |
  |---|---|---|---|
  | sin escudo | **70,2 %** | 28,6 % | 0 |
  | 0,9 | 68,1 % | 25,8 % | 14 |
  | 0,7 | 60,2 % | 28,4 % | 29 |
  | 0,5 | 55,2 % | 29,7 % | 40 |
  | 0,3 | 49,5 % | 32,0 % | 56 |

  Con umbral 0,9 hay algo menos de choques, pero más veces se agota el tiempo (del 1 % al 6 %): el escudo frena maniobras que iban bien. Según la regla fijada, se elige "sin escudo", y el examen no se hace, porque repetiría el de F_pert.
- **Segunda ronda, mirando solo 0,3 o 0,5 s:** peor todavía. Interviene menos (5–25 pasos por episodio), pero hay **más** choques (30–38 %) y se completa el 57–68 %. Las órdenes alternativas, como girar al tope o dar marcha atrás, chocan por sí mismas.
- **Conclusión del escudo:** prever bien el choque no basta. Hace falta una buena alternativa, y una orden mantenida, elegida entre unas pocas candidatas, no lo es. Lo que habría que imaginar es la política reaccionando, pero esta necesita la observación completa, y el modelo solo produce su resumen interno.
- **MPPI no llega a ninguna parte:** 0 % de maniobras completadas en los tres niveles. Casi siempre se agota el tiempo (98 %) con el vehículo a 9,5 m del objetivo, tras recorrer solo 4 m (F_pert recorre 14 m). Con 2 s de horizonte, el coste no ve que hay que alejarse para poder girar. Es el riesgo que ya anotaba el README: para una maniobra de 20 s con cambios de marcha haría falta un coste a largo plazo (por ejemplo, el crítico de PPO o la distancia al camino guía).

### 10 de noviembre (noche): camino guía con margen y alarma de parada

Dos pruebas en paralelo. Los criterios se fijaron antes de lanzar nada.

**1. Reentrenar con el camino guía con margen (E_pert_margen y su alumno F_pert_margen).**
- **Por qué.** El camino guía marca la recompensa (se premia avanzar a lo largo de él) y los puntos de salida del currículo, y se planificó sin margen de seguridad. Medido en 148 escenarios de la biblioteca:
  - pasa a una mediana de **8 cm** de las filas, y en el 10 % de los escenarios a 1 cm o menos;
  - el plan con margen que sigue la clásica se queda a **22 cm**.
- **Corrección a lo que dije por la tarde.** Pensaba que la guía también explicaba por qué E_pert se sale por arriba de la cabecera (10,4 % frente al 4,4 % de la clásica). No es así: el plan con margen sube más en la cabecera (mediana de 1,15 m al borde superior, frente a 1,94 m de la guía actual). Ese fallo podría incluso aumentar.
- **Cambio:** solo cambia el camino guía (opción `ref_planes` del entorno). El resto es igual que E_pert y F_pert, y el examen no cambia, porque no usa guía.
- **Criterio:** mejora si supera a E_pert (o F_pert) en éxito en algún nivel de perturbación (Welch, p < 0,05) sin empeorar en ninguno. Se mira también qué fallos cambian: filas, borde superior, tiempo.

**2. El modelo del mundo como alarma de parada.**
- **Qué hace.** F_pert conduce. Si el modelo prevé un choque, el vehículo para y se queda parado para avisar al operador. A diferencia del escudo, no necesita una orden alternativa buena.
- **Ajuste**, elegido en 400 escenarios de la biblioteca de entrenamiento, nunca en el examen:
  - horizonte imaginado: 0,3, 0,5 o 1 s;
  - umbral: 0,99, 0,999 o 0,9999;
  - pasos seguidos por encima del umbral: 1 o 3.
- **Regla de elección:** entre los ajustes que interrumpen como mucho el 5 % de las maniobras que F_pert completa, el que evita más choques.
- **Criterio:** sirve si reduce los choques de F_pert en los tres niveles del examen (Welch, p < 0,05), con como mucho un 5 % de paradas innecesarias.
- **Comparación con las otras alarmas:** se mide también como en el experimento 02 (AUC de choque con 1 s de antelación), para compararla con la alarma JEPA (0,53) y la de movimiento real (0,50).

**Corrección del escudo de esta tarde.** Los umbrales que probé (0,3–0,9) eran demasiado bajos.
- **El error:** al entrenar, los choques pesan unas 630 veces más porque son muy raros (0,16 % de los pasos). Por eso el riesgo que da el modelo está muy inflado: 0,9 corresponde a ~1,5 % de probabilidad real de choque, 0,99 a ~14 %, 0,999 a ~61 % y 0,9999 a ~94 %.
- **Consecuencia:** el escudo intervenía casi sin peligro.
- **Lo que se repite:** la calibración con umbrales 0,99 / 0,999 / 0,9999, mirando 1 s y 0,3 s, con la misma regla de elección (en la biblioteca). La conclusión de la tarde ("el escudo no ayuda") queda pendiente de esta repetición.

### 11 de noviembre: resultados del camino con margen, la alarma de parada y el escudo

> **En breve:** el camino guía con margen no mejora nada. **El modelo del mundo, usado como alarma de parada, reduce los choques de F_pert a menos de la mitad** en los tres niveles sin perder maniobras. El escudo con umbrales bien escalados no cambia nada.

**1. Camino guía con margen: no mejora.** Ni el oráculo (E_pert_margen) ni su alumno (F_pert_margen) superan a los originales en ningún nivel, así que no se cumple el criterio. Maniobras completadas (10 repeticiones, sobre las posibles; p de Welch frente al original):

| Nivel de perturbación | E_pert | E_pert_margen | F_pert | F_pert_margen |
|---|---|---|---|---|
| 0 | 57,1 % | 54,6 % (p = 0,68) | 58,1 % | 56,3 % (p = 0,76) |
| 0,5 | 57,6 % | 55,4 % (p = 0,65) | 57,9 % | 57,2 % (p = 0,88) |
| 1 | 53,8 % | 51,8 % (p = 0,67) | 53,2 % | 53,7 % (p = 0,92) |

- **Los fallos apenas cambian.**
  - Choques con las filas: 21,8 % frente a 17,5 % sin perturbaciones (no significativo).
  - Salidas por el borde superior: 11,0 % frente a 10,4 %. Suben un poco, como se preveía tras la corrección; con el alumno a nivel 1 la diferencia es significativa, aunque pequeña (16,0 % frente a 15,2 %, p = 0,04).
  - Tiempo agotado: algo menos (8,6 % frente a 10,4 %, no significativo).
- **Por qué no ayuda.** En las maniobras completadas, la política pasa a la misma distancia de las filas con una guía que con otra: mediana de 23–24 cm, aunque la guía nueva deja 22 cm y la antigua 8. Es decir, la política no copia la guía de cerca: la guía orienta el aprendizaje, pero no marca por dónde pasa el vehículo. El techo de la política no está en la guía.

**2. Alarma de parada: funciona.**
- **Ajuste elegido** en la biblioteca de entrenamiento: mirar 1 s adelante y parar en cuanto el riesgo supera 0,99 (~14 % de probabilidad real). Con 0,999 apenas salta y con 0,9999 no salta nunca.
- **Examen** (10 repeticiones de F_pert):

  | Nivel | Choques: F_pert → con alarma | Completadas: F_pert → con alarma | Paradas innecesarias | Imposibles sin chocar |
  |---|---|---|---|---|
  | 0 | 39,5 % → **16,2 %** | 58,1 % → 56,1 % | 3,6 % | 7 % → **91 %** |
  | 0,5 | 41,0 % → **17,4 %** | 57,9 % → 56,6 % | 2,4 % | 5 % → **84 %** |
  | 1 | 43,3 % → **18,4 %** | 53,2 % → 51,6 % | 3,1 % | 7 % → **84 %** |

- **Cumple el criterio:** menos choques en los tres niveles (p < 0,0001), con un 2–4 % de paradas innecesarias (el límite era 5 %). La bajada de 1–2 puntos en maniobras completadas no es significativa.
- **Cómo se comporta:**
  - Para el vehículo en el 28–31 % de los intentos.
  - En 9 de cada 10 de esas paradas, F_pert sin alarma iba a chocar.
  - Para con una mediana de 0,9 s de antelación al choque.
- **Escenarios imposibles:** antes, F_pert chocaba en casi todos. Con la alarma se detiene sin chocar en el 84–91 %, que es justo lo que pedía el examen ("reconocer un caso imposible").
- **Ojo:** parar no es completar la maniobra. En un despliegue, cada parada sería un aviso al operador para que la termine él, y eso pasaría en unos 3 de cada 10 intentos.
- **Comparada con las alarmas del experimento 02** (mismo protocolo: avisar del choque con 1 s de antelación):
  - Choques: AUC 0,63, frente a 0,53 de la JEPA y 0,50 de la de movimiento real.
  - Escenarios imposibles: 0,87, frente a 0,71 y 0,50.
  - Dinámica no modelada: la de movimiento real sigue siendo la mejor (0,84 frente a 0,54).
  - El AUC es más bajo que el 0,94 del modelo porque este protocolo exige avisar con al menos 1 s, y la alarma suele saltar algo más tarde (0,9 s).

**3. Escudo con umbrales bien escalados: no cambia nada.**
- **En la biblioteca:** con umbrales de 0,99 o más completa lo mismo que sin escudo (70,2 %).
- **En el examen:** la regla eligió 0,999 por empate y se examinó igualmente. El resultado es idéntico a F_pert en los tres niveles.
- **Por qué:** interviene en el 9–11 % de los intentos, casi siempre en los que F_pert iba a chocar (98 %), pero no evita ninguno.
- **Diferencia con la alarma:** la alarma salta antes (umbral 0,99) y deja el vehículo parado. El escudo, en cuanto pasa el peligro inmediato, devuelve el control a F_pert.

**Conclusión del experimento 04:** el modelo del mundo sirve para **avisar y parar**, no para **corregir** la conducción. Como alarma de parada reduce los choques a menos de la mitad sin perder maniobras.

### 11 de noviembre (tarde): imaginar antes de actuar (experimento 10)

> **En breve:** si el vehículo, antes de actuar, simula cómo acabaría la maniobra con cada una de las 10 políticas entrenadas y sigue la que mejor acaba, **completa el 80 % de las maniobras posibles en lugar del 58 %**, y los choques bajan del 40 % al 5 %. Es la mayor mejora del trabajo.

**Por qué.**
- Estimar mejor el vehículo ya no sube el éxito: el límite está en cómo conduce la política (8 de noviembre).
- Pero las 10 repeticiones de F_pert fallan en escenarios distintos. Si en cada escenario se usara la que acierta, se completaría el 85 % de las maniobras posibles sin perturbaciones, frente al 58 % de una sola.
- No se puede saber de antemano cuál acertará a partir del viñedo y del vehículo: lo intentó el selector del 10 de noviembre y no lo consiguió. Pero sí se puede **probar**: el vehículo conoce el mapa del viñedo y una estimación de cómo es él mismo, así que puede simular la maniobra antes de hacerla.

**Cómo funciona.** Cada medio segundo:
1. Un **simulador interno** copia el estado del vehículo: posición, velocidad, volante y marcha.
2. Simula hasta el final de la maniobra lo que pasaría con cada candidata:
   - cada una de las 10 políticas E_pert, con la estimación del vehículo que da el alumno de F_pert;
   - y la opción de parar y quedarse parado.
3. Se queda con la mejor:
   - completar gana a quedarse sin tiempo, y quedarse sin tiempo gana a chocar;
   - entre las que completan, la que pasa más lejos de las filas y de los bordes.
4. Conduce con ella hasta la siguiente decisión.

Detalles:
- El simulador interno es el mismo modelo del vehículo que usa la solución clásica. No conoce la dinámica no modelada (deslizamiento, holgura, retardos), así que con perturbaciones se equivoca; decidir de nuevo cada medio segundo lo corrige en parte.
- Cada decisión tarda unos 90 ms en un núcleo del CESGA, menos de lo que hay entre decisiones (500 ms).
- La técnica se llama ***rollout***: una política aprendida de antemano se mejora mientras conduce, simulando (Bertsekas, *Lessons from AlphaZero*, 2022).

**Resultados** (examen completo, 10 repeticiones; maniobras completadas sobre las posibles, choques sobre todos los escenarios):

| Perturbaciones | Completadas: F_pert → simulando | Choques | Escenarios imposibles reconocidos |
|---|---|---|---|
| Ninguna | 58 % → **80 %** (p = 0,0002) | 40 % → **5 %** | 7 % → 94 % |
| Medias | 58 % → **77 %** (p = 0,0003) | 41 % → **7 %** | 5 % → 88 % |
| Máximas | 53 % → **72 %** (p = 0,0002) | 43 % → **7 %** | 7 % → 91 % |

- **Cumple el criterio fijado de antemano** en los tres niveles.
- **Lo que más gana son los viñedos nuevos** (de 55 % a 91 % sin perturbaciones) y los casos límite (de 45 % a 64 %). Con vehículos nuevos gana menos (de 56 % a 67 %), porque ahí la estimación del vehículo es peor y el simulador interno se equivoca más.
- **Supera a la solución clásica**, incluso a la que conoce el vehículo exacto (66 %), en todos los tipos de escenario.
- **El coste:** a veces se queda parado, cuando prevé que todas las políticas chocarían. Por eso se agota el tiempo más a menudo (del 8 % al 14 % sin perturbaciones). En un despliegue, cada parada sería un aviso al operador.

**Tres variantes para entender de dónde sale la mejora:**

| Variante | Sin perturbaciones | Medias | Máximas | Choques (sin pert.) |
|---|---|---|---|---|
| F_pert sola | 58 % | 58 % | 53 % | 40 % |
| Simulando con su propia política y 8 variaciones de la orden | 58 % | 56 % | 52 % | 6 % |
| **Simulando las 10 políticas** | **80 %** | **77 %** | **72 %** | **5 %** |
| Simulando las 10 políticas, sin la opción de parar | 83 % | 79 % | 74 % | 21 % |
| Techo: simulando con el vehículo real (oráculo) | 84 % | 82 % | 76 % | 0 % |

<sub>El techo hay que compararlo con el oráculo E_pert solo (57 / 58 / 54 %).</sub>

- **La mejora viene de poder elegir entre políticas distintas.** Con una sola política, simular solo sirve para parar a tiempo (los choques bajan al 6 %), no para completar más maniobras: variar un poco la orden no encuentra soluciones nuevas.
- **La opción de parar cambia unos 2 puntos de éxito por cuatro veces menos choques** (5 % frente a 21 %).
  - Para cuando prevé que todas las políticas chocarían. La mitad de las paradas llegan antes de 2 s.
  - Cuando parar cambia el resultado, en 9 de cada 10 casos evita un choque, y en 1 pierde una maniobra que se habría completado.
- **Con el vehículo real en el simulador interno se llegaría al 84 % y no chocaría nunca** sin perturbaciones. La estimación del alumno cuesta unos 4 puntos.

**Cautelas.**
- Usa 10 políticas entrenadas, es decir, 10 veces el entrenamiento de una. Pero entrenar más una sola no mejoraba (E_pert_largo, 9 de noviembre).
- Las 10 repeticiones comparten las mismas 10 políticas. Solo cambian el alumno que estima el vehículo y la política con que empieza, así que su dispersión subestima la variabilidad real.
- La primera prueba se hizo en local con el examen (repetición 0, sin perturbaciones), con los ajustes ya fijados. No se cambió nada después.

**Segunda ronda: más políticas en la reserva.**
- **La elección se hizo con escenarios de entrenamiento, no con el examen** (perturbaciones medias, 3 repeticiones). Las candidatas eran:
  - una reserva de 40 o 70 políticas ya entrenadas (A-RMA, entrenamiento largo, suaves, camino con margen, E);
  - imaginar varios vehículos posibles.
- **Ganó la de 70 políticas:** 82,5 % de maniobras completadas, frente al 76,4 % de la de 10 y el 70,2 % de F_pert.
- **En el examen también mejora a la primera ronda en los tres niveles** (10 repeticiones):

| Perturbaciones | F_pert | 10 políticas | **70 políticas** | Choques (70) |
|---|---|---|---|---|
| Ninguna | 58 % | 80 % | **85 %** (p = 2·10⁻⁷ frente a 10) | 6 % |
| Medias | 58 % | 77 % | **80 %** (p = 4·10⁻⁵) | 8 % |
| Máximas | 53 % | 72 % | **75 %** (p = 2·10⁻⁵) | 8 % |

- **El coste:** cada decisión tarda unos 270 ms, todavía dentro de los 500 ms disponibles.

### 12 de noviembre: imaginar varios vehículos e identificar el vehículo mientras conduce

> **En breve:** el vehículo identifica cómo es él mismo mientras conduce, comparando lo que hace con lo que predice su simulador interno, y usa ese vehículo para imaginar la maniobra. **Completa el 89 % de las maniobras posibles sin perturbaciones, el 85 % con las medias y el 80,5 % con las máximas**, y casi nunca choca (0,3–0,7 %). F_pert completaba el 58 / 58 / 53 % y chocaba en el 40 %.

**1. Tercera ronda: 70 políticas, imaginando varios vehículos.**
- **Qué es.** Cada candidata se imagina con dos tipos de vehículo y se puntúa con la media de los 5:
  - el vehículo estimado;
  - 4 vehículos con perturbaciones sorteadas (deslizamiento, holgura, retardos…).

  Así se buscan maniobras que salgan bien aunque el vehículo no sea exactamente el estimado.
- **Para que quepa en el tiempo:** primero se imaginan las 70 políticas con el vehículo estimado. Después, solo las 8 mejores (más la actual y parar) con los otros 4 vehículos.
- **Resultado** (examen, 10 repeticiones):

| Perturbaciones | 70 políticas | + varios vehículos | Choques |
|---|---|---|---|
| Ninguna | 85 % | 84 % (p = 0,38) | 6 % → 5 % |
| Medias | 80 % | **81 %** (p = 0,047) | 8 % → **5 %** |
| Máximas | 75 % | **77 %** (p = 0,0006) | 8 % → **6 %** |

- **Cumple el criterio fijado de antemano:** mejora con perturbaciones y no empeora de forma significativa sin ellas.
- **Reconoce más escenarios imposibles:** se detiene sin chocar en el 91–93 % de ellos, frente al 85–88 % de antes.
- **Tiempo:** cada decisión tarda unos 420 ms, dentro de los 500 ms disponibles.
- **Dónde gana:** en los escenarios de entrenamiento había salido medio punto por debajo. La ventaja aparece sobre todo con las perturbaciones máximas, más fuertes que las del entrenamiento.

**2. ¿Cuánto vale imaginar con el vehículo correcto?** Prueba en escenarios de entrenamiento, con 10 políticas y 3 repeticiones:

| El simulador interno usa… | Sin perturbaciones | Choques | Perturbaciones medias | Choques |
|---|---|---|---|---|
| el vehículo que estima el alumno | 81 % | 3,9 % | 76 % | 5,2 % |
| el vehículo real | 82 % | **0,1 %** | 80 % | 1,5 % |
| el vehículo real y sus perturbaciones | – | – | 80 % | **0,1 %** |

- **Con el vehículo correcto casi desaparecen los choques** y se completan entre 1,5 y 3 puntos más.
- **Esto matiza lo del 8 de noviembre.** Para conducir, la estimación del alumno basta. Para imaginar la maniobra entera (hasta 30 s), sus errores se acumulan y sí importan.
- Que las políticas reciban también el vehículo real solo añade algo sin perturbaciones (1,6 puntos).

**3. Identificar el vehículo mientras conduce, con el propio simulador interno.**
- **Cómo funciona.** Es un **filtro de partículas** con 512 "vehículos posibles". Cada uno tiene su batalla, su giro máximo, sus retardos y sus perturbaciones.
  - En cada paso, cada vehículo posible predice lo que haría con la orden enviada. Los que aciertan ganan peso y los que fallan lo pierden.
  - Antes de cada decisión se generan vehículos nuevos parecidos a los que mejor explican lo visto.
- **Puede llegar al vehículo exacto:** con el vehículo real, la predicción del simulador es exacta (comprobado).
- **Una limitación.** El subviraje (girar menos de lo que marcan las ruedas) no se distingue de una batalla más larga. Por eso se estima la batalla "efectiva", que es la que dice cómo girará el vehículo.
- **Comparado con el alumno**, con F_pert conduciendo 30 escenarios de entrenamiento:

| Perturbaciones | Error a los 3 s: alumno → filtro | Error a los 10 s: alumno → filtro |
|---|---|---|
| Ninguna | 0,05 → 0,04 | 0,11 → **0,02** |
| Medias | 0,06 → 0,07 | 0,10 → **0,04** |
| Máximas | 0,08 → 0,07 | 0,11 → **0,04** |

<sub>Error en los retardos y el giro máximo: 0 = exacto, 1 = todo el rango de entrenamiento. En la batalla efectiva la ventaja es mayor: a los 10 s, de 0,13–0,28 a 0,03–0,09.</sub>

- **El alumno solo mira los últimos 3 s**, así que su error no baja con el tiempo.
- **El filtro acumula todo lo visto:** a los 10 s es entre 2,5 y 5 veces más preciso.
- **Al principio, el alumno gana** estimando el giro máximo.

**En marcha (cuarta ronda).** Se prueba imaginar con el vehículo que identifica el filtro, en tres variantes:
- solo con el vehículo más probable;
- con el más probable y 4 muestras del filtro;
- igual, pero dando también a las políticas la estimación del filtro en lugar de la del alumno.

La elección se hace en escenarios de entrenamiento (sin perturbaciones y con las medias). La elegida pasa al examen frente a la tercera ronda. Antes de lanzarla se aceleró el simulador interno, sin cambiar sus resultados.

**Elección en escenarios de entrenamiento** (3 repeticiones; media sin perturbaciones y con las medias):

| Variante | Completadas | Choques | Tiempo por decisión |
|---|---|---|---|
| Tercera ronda (referencia) | 83,5 % | 2,1–2,9 % | 418 ms |
| Filtro: solo el vehículo más probable | 84,3 % | 0,6–0,8 % | 285 ms |
| Filtro: el más probable y 4 muestras | **85,4 %** | 0,5–0,9 % | 478 ms |
| Igual, y las políticas reciben la estimación del filtro | 85,0 % | 0,3–1,0 % | 413 ms |

- **Imaginar con el vehículo identificado completa unos 2 puntos más y divide los choques entre 3 y 6.**
- **La regla fijada elige la última:** queda a menos de 1 punto de la mejor y tarda menos. Hacen el mismo cálculo, así que la diferencia de tiempo seguramente viene de los ordenadores del CESGA. Se aplica la regla tal como se escribió.
- **Al final de cada maniobra, el filtro estima el vehículo con un error de 0,03, frente a 0,19 del alumno.**

**Resultado en el examen** (10 repeticiones). **Cumple el criterio en los tres niveles, y es el mejor resultado del trabajo:**

| Perturbaciones | F_pert | 70 políticas + varios vehículos | **+ vehículo identificado** | Choques |
|---|---|---|---|---|
| Ninguna | 58 % | 84 % | **89 %** (p = 1·10⁻⁷) | 5,2 % → **0,7 %** |
| Medias | 58 % | 81 % | **85 %** (p = 4·10⁻⁷) | 5,1 % → **0,3 %** |
| Máximas | 53 % | 77 % | **80,5 %** (p = 6·10⁻⁷) | 6,2 % → **0,3 %** |

- **Casi no choca:** de cada 300 escenarios, solo 1 o 2 acaban en choque. F_pert chocaba en 120.
- **Reconoce casi todos los escenarios imposibles:** sin perturbaciones se detiene sin chocar en el 100 %.
- **Lo que más gana son los vehículos nuevos**, fuera del rango de entrenamiento:
  - de 69 % a 79 % sin perturbaciones, y de 61 % a 74 % con las máximas;
  - ahí el alumno se equivoca mucho al estimar el vehículo (error 0,4) y el filtro poco (0,06–0,08).
- **El coste:**
  - con perturbaciones máximas se queda sin tiempo algo más a menudo (19,5 % frente a 17,2 %), porque prefiere parar a arriesgarse;
  - cada decisión tarda unos 460 ms, todavía dentro de los 500 ms.
- **Cautela:** como en las rondas anteriores, las 10 repeticiones comparten las 70 políticas. Su dispersión subestima la variabilidad real.

### 12 de noviembre (tarde): retroceder y volver a intentarlo, en vez de quedarse parado

> **En breve:** cuando el vehículo prevé que ninguna política acabaría bien, en lugar de quedarse parado imagina también retroceder 2 o 3 s y después cada una de las 8 políticas mejor puntuadas. **Completa el 95 % de las maniobras posibles sin perturbaciones, el 92 % con las medias y el 87,5 % con las máximas**, frente al 89 / 85 / 80,5 % de la cuarta ronda, y sigue sin chocar casi nunca.

**Por qué.** Tras la cuarta ronda, casi todos los fallos eran quedarse sin tiempo, no choques. En casi todos ellos el vehículo se paraba al empezar, porque preveía que las 70 políticas fallarían desde la posición de salida.

**Cuánto se podía ganar** (escenarios de entrenamiento, con el vehículo real en el simulador). De los escenarios en que se quedaba parado:
- en solo el 7 % alguna política acertaba desde la salida: las paradas eran reales, no un error de estimación;
- con una maniobra corta delante (sobre todo **retroceder 2–3 s**), en dos tercios sí acertaba alguna.

**Cómo funciona.** Solo cuando lo mejor sería parar:
1. El vehículo imagina 6 maniobras de marcha atrás (volante recto o a cada lado, durante 2 o 3 s), cada una seguida de las 8 políticas mejor puntuadas.
2. Las evalúa como siempre: con el vehículo más probable y después con 4 muestras del filtro.
3. Si alguna supera a parar, la ejecuta y sigue replanificando cada medio segundo.

Está comprobado que lo que imagina para una maniobra es lo que ocurre al ejecutarla.

**Elección en escenarios de entrenamiento** (3 repeticiones):

| Variante | Sin perturbaciones | Medias | Choques |
|---|---|---|---|
| Cuarta ronda | 86 % | 84 % | 0,3–1 % |
| Recuperación con 18 maniobras (adelante y atrás) | 96 % | 94 % | 0 % |
| **Recuperación solo marcha atrás (6)** | 95 % | 93 % | 0 % |

La regla fijada elige la de marcha atrás: queda a menos de 1 punto y es algo más barata.

**Resultado en el examen** (300 escenarios por nivel):

| Perturbaciones | F_pert | Cuarta ronda | **Quinta ronda** | Escenarios: gana / pierde | Choques |
|---|---|---|---|---|---|
| Ninguna | 58 % | 89 % | **95 %** | 18 / 1 (p = 8·10⁻⁵) | 1 de 300 |
| Medias | 58 % | 85 % | **92 %** | 20 / 1 (p = 2·10⁻⁵) | 2 de 300 |
| Máximas | 53 % | 80,5 % | **87,5 %** | 19 / 0 (p = 4·10⁻⁶) | 1 de 300 |

- **Cumple el criterio fijado en los tres niveles.**
- El tiempo agotado se reduce casi a la mitad (del 10–20 % al 4–13 %).
- **Coste:**
  - reconoce un poco menos los escenarios imposibles con perturbaciones medias (97 % → 94 %): en 2 de ellos la maniobra acabó en choque;
  - cada decisión sigue tardando unos 465 ms.
- **Cautela estadística:** desde la cuarta ronda, las 10 repeticiones apenas se diferencian entre sí, porque las políticas reciben la estimación del filtro, no la del alumno. Por eso la comparación se hace escenario a escenario (prueba de McNemar, repetición 0) y no entre repeticiones.

## 5. Limitaciones actuales

- **El paso A solo funciona en su escenario exacto.** Es lo esperado para la referencia inferior, pero también significa que la técnica de entrenamiento actual produce políticas que memorizan; B–F mostrarán si la variedad lo corrige.
- **El entrenamiento falla a veces:** 1 de 5 repeticiones del paso A no aprendió la maniobra. La corrección del currículo está pendiente de comprobar.
- **Conduce a golpes.** Lleva el volante casi siempre al tope y la velocidad a tirones (se ve en las gráficas). En simulación funciona, pero para el vehículo real habrá que premiar una conducción más suave.
- **Depende de un camino precalculado para este escenario.** Para B–F, donde el escenario cambia en cada intento, hará falta calcular el camino guía en cada intento.
- **En un vehículo ideal, la solución clásica con el vehículo exacto gana** (66 % frente a 58 %), aunque es más lenta. Con dinámica no modelada gana el aprendizaje (53 % frente a 43 % con las perturbaciones máximas).
- **Estimar mejor el vehículo no se traduce en más maniobras completadas** (E_full, A-RMA, identificación mientras conduce). El motivo: el alumno F_pert ya rinde como el oráculo con el vehículo exacto, así que el límite está en la política. La excepción es imaginar la maniobra (experimento 10): ahí el vehículo correcto vale entre 1,5 y 3 puntos y casi todos los choques.
- **Tampoco está en el camino guía:** reentrenar con uno que deja más margen a las filas no cambia nada, porque la política no lo sigue de cerca.
- **Simular antes de actuar necesita un modelo del vehículo y cálculo a bordo.** El experimento 10 usa el mismo modelo que la solución clásica, más 10 a 70 políticas entrenadas. Cada decisión tarda de 90 a 465 ms en un núcleo del CESGA. Con el vehículo real habrá que comprobar que el modelo nominal se parece lo bastante, y que el ordenador del Twizy llega a tiempo.

## 6. Decisiones pendientes

- **Calles estrechas.** Con el tamaño del Twizy, las calles más estrechas del rango de la propuesta (1,8 m) apenas dejan margen, y ~10 % de los escenarios aleatorios empiezan ya chocando. Opciones: subir el mínimo, variar también la anchura del vehículo o descartar los escenarios imposibles.
- **Criterios del examen (decisiones provisionales, a confirmar con los directores):** cuánto se sale de rango cada situación fuera de distribución, la definición de maniobra posible (como mucho 5 tramos) y "reconocer un caso imposible" = no chocar en él. La política no tiene una acción explícita de "abortar"; habría que valorar si añadirla.
- **Preguntas para el grupo del CSIC:** si ya usan ROS 2; cómo se envían exactamente las órdenes; cuánto tarda de verdad el cambio de marcha; ángulo máximo de las ruedas; si tienen simulador; y si hay registros para medir cuánto tarda el vehículo en responder.

## 7. Próximos pasos

0. **Imaginar antes de actuar (experimento 10):** hecho. Del 58 % al 80 % de maniobras completadas con 10 políticas, al 85 % con 70, al 89 / 85 / 80,5 % identificando el vehículo con un filtro de partículas, y al **95 / 92 / 87,5 %** retrocediendo y volviendo a intentarlo en vez de quedarse parado, con choques por debajo del 1 %. Falta medir cuánto tarda cada decisión en un ordenador como el del Twizy.
1. **Modelo del mundo aprendido (experimento 04):** hecho. Prevé los choques (AUC 0,94). Como alarma de parada reduce los choques de F_pert a menos de la mitad sin perder maniobras; como escudo o planificador (MPPI) no mejora. Queda probar la alarma junto al relevo híbrido y, si se sigue con MPPI, darle un coste a largo plazo (el crítico de PPO o la distancia al camino guía).
2. **Solución híbrida clásica + aprendida:** hecha. El relevo es la mejor variante: el oráculo supera a sus dos piezas, y el desplegable solo a la clásica. El selector no aporta. El residual necesitaría una replanificación más barata para poder entrenarse (por ejemplo, reconectar con el plan con una curva de Reeds-Shepp en lugar de Hybrid A*).
3. Volante por velocidad de giro: hecho; reduce la brusquedad a la mitad, pero pierde en los casos límite. Falta fijar el límite con el dato real del Twizy.
4. Alarma de movimiento real: hecha; detecta la dinámica no modelada (AUC 0,84) pero no los choques. Queda integrarla como aviso al operador o como disparador de la identificación mientras conduce.
5. *(Aplazado, decisión del 5 de noviembre)* Prueba en el Twizy real a través de ROS. Se deja para más adelante; hasta entonces el trabajo sigue en simulación.

---

## Glosario

| Término | Qué significa aquí |
|---|---|
| **Aprendizaje por refuerzo (RL)** | Aprender a decidir por ensayo y error, guiándose por una recompensa. |
| **Política** | La red neuronal que, en cada instante, decide la velocidad y el volante. |
| **Recompensa** | Puntuación que da el simulador tras cada decisión; la política aprende a maximizarla. |
| **Episodio / intento** | Una maniobra completa, desde que sale hasta que llega, choca o se agota el tiempo. |
| **PPO** | El algoritmo de RL usado (*Proximal Policy Optimization*), estándar y estable. |
| **Aleatorización de dominio** | Cambiar a propósito las condiciones del simulador durante el entrenamiento para que la política generalice. |
| **Oráculo** | Política que recibe información que en la realidad no tendría (los parámetros exactos); sirve como techo de comparación. |
| **Backplay** | Empezar los intentos cerca del final del camino guía e ir retrocediendo el punto de partida. |
| **Currículo** | Ordenar el aprendizaje de lo fácil a lo difícil. |
| **Hybrid A\*** | Algoritmo clásico que busca un camino válido para un coche teniendo en cuenta su tamaño y su giro. |
| **Cabecera** | Franja libre al final de las filas donde el vehículo da la vuelta. |
| **Sim-to-real** | Llevar al vehículo real lo aprendido en simulación. |
