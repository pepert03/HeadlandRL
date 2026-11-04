# HeadlandRL: informe de seguimiento

Este documento explica el proyecto a alguien que no lo conoce y recoge, en orden, lo que se va haciendo, por qué y con qué resultado. Se actualiza a medida que avanza el trabajo.

**Última actualización:** 5 de noviembre de 2026

---

## Resumen

| | |
|---|---|
| **Objetivo** | Que un vehículo agrícola aprenda por sí solo a cambiar de calle en un viñedo, y estudiar cómo hacer que eso funcione en viñedos y vehículos distintos de los vistos durante el entrenamiento. |
| **Vehículo de referencia** | El Renault Twizy que el Centro de Automática y Robótica (CSIC-UPM) automatizó para inspeccionar viñedos. |
| **Dónde estamos** | **Pasos A–F** entrenados y examinados (10 repeticiones). Sin perturbaciones, **D a ciegas rinde igual que el oráculo E** (63 % frente a 63 %) y F iguala al oráculo. Al entrenar también con dinámica que el modelo no describe (deslizamiento, holgura, retardos), **el oráculo E_pert supera a la política a ciegas** en 10 puntos con vehículos nuevos y 12 en los casos límite, y **su alumno F_pert, que deduce el vehículo del historial, lo iguala**: es el mejor modelo del estudio y el primer resultado positivo del paso F. El oráculo con resumen aprendido (E_lat) salió peor y no mejora separando sus redes. Antes: **pasos A, B y C**. A (sin variedad) memoriza su escenario y fuera de él casi nunca completa la maniobra (0–2 %). **B (viñedos variados) completa entre el 43 % y el 73 %** según la situación; su punto débil son las calles estrechas. **C (vehículos variados) maneja casi cualquier vehículo en el viñedo de siempre (94 %)**, pero falla en cuanto cambia el viñedo (2–10 %). |
| **Lo siguiente** | Preparar F_pert para el vehículo real: conducción más suave y menos cambios de marcha, y la solución clásica de comparación (Hybrid A* con marcha atrás). |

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

## 5. Limitaciones actuales

- **El paso A solo funciona en su escenario exacto.** Es lo esperado para la referencia inferior, pero también significa que la técnica de entrenamiento actual produce políticas que memorizan; B–F mostrarán si la variedad lo corrige.
- **El entrenamiento falla a veces:** 1 de 5 repeticiones del paso A no aprendió la maniobra. La corrección del currículo está pendiente de comprobar.
- **Conduce a golpes.** Lleva el volante casi siempre al tope y la velocidad a tirones (se ve en las gráficas). En simulación funciona, pero para el vehículo real habrá que premiar una conducción más suave.
- **Depende de un camino precalculado para este escenario.** Para B–F, donde el escenario cambia en cada intento, hará falta calcular el camino guía en cada intento.
- **La solución clásica de comparación aún no sirve:** solo sabe ir hacia delante, y este escenario exige marcha atrás.

## 6. Decisiones pendientes

- **Calles estrechas.** Con el tamaño del Twizy, las calles más estrechas del rango de la propuesta (1,8 m) apenas dejan margen, y ~10 % de los escenarios aleatorios empiezan ya chocando. Opciones: subir el mínimo, variar también la anchura del vehículo o descartar los escenarios imposibles.
- **Criterios del examen (decisiones provisionales, a confirmar con los directores):** cuánto se sale de rango cada situación fuera de distribución, la definición de maniobra posible (como mucho 5 tramos) y "reconocer un caso imposible" = no chocar en él. La política no tiene una acción explícita de "abortar"; habría que valorar si añadirla.
- **Preguntas para el grupo del CSIC:** si ya usan ROS 2; cómo se envían exactamente las órdenes; cuánto tarda de verdad el cambio de marcha; ángulo máximo de las ruedas; si tienen simulador; y si hay registros para medir cuánto tarda el vehículo en responder.

## 7. Próximos pasos

1. Sobre F_pert, que pasa a ser el modelo de referencia: corregir los "ajustes de aparcamiento" (coste por cambio de marcha, tiempo mínimo en cada marcha) y suavizar la conducción.
2. Solución clásica de comparación: Hybrid A* + controlador que siga el camino, con marcha atrás.
3. Prueba en el Twizy real a través de ROS; antes, comprobar cómo traduce su `cmd_vel` las órdenes de giro a baja velocidad.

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
