# HeadlandRL: informe de seguimiento

Este documento explica el proyecto a alguien que no lo conoce y recoge, en orden, lo que se va haciendo, por qué y con qué resultado. Se actualiza a medida que avanza el trabajo.

**Última actualización:** 25 de noviembre de 2026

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
| **Novedades (13 nov.)** | Animaciones del mejor modelo y material de resultados para la memoria. **El modelo nunca da la vuelta "en bombilla"** (solo hacia delante): siempre retrocede, y en cabeceras profundas tarda hasta el doble (27,6 s frente a unos 13 s en un escenario). |
| **Novedades (17 nov.)** | **Revisión completa, sin cambios todavía.** Dos fallos de código: la semilla del simulador se ignora y "la mejor" política se elige con 20 escenarios al azar. El examen no cubre giros a izquierdas, ruido en los sensores ni perturbaciones distintas de las que el modelo ya conoce. Las paredes laterales artificiales del simulador estorban al giro en bombilla. |
| **Novedades (17 nov., correcciones)** | Corregidos los dos fallos de código. El simulador y el examen miden ya giros a izquierdas, ruido de sensores, dinámica que nadie conoce y si el vehículo puede seguir por la calle. Examen nuevo de 600 escenarios y destilado del planificador en una sola red, escritos. Resultados pendientes. |
| **Novedades (17 nov., robustez)** | **El resultado se sostiene en un examen nuevo y más duro.** En 600 escenarios nuevos el mejor modelo completa el 97,6 / 93,7 / 89,5 %, sin choques. Con ruido de sensores pierde 1,5 puntos; con dinámica que nadie conoce, 3,5; con las dos cosas, 4,6 (89,1 %), y choca en el 3,8 %. Cumple el criterio fijado. Giros a izquierdas, sin diferencia. Unos 6 puntos son maniobras de más de 5 tramos. Reentrenar con las correcciones no cambia nada. |
| **Novedades (17 nov., destilado)** | **Una sola red aprende buena parte del planificador.** Completa el 80–82 % en escenarios de entrenamiento (F_pert 70 %, planificador 93 %) y decide en 9 ms en vez de 500. En el examen nuevo, la mejor de las dos completa el 73,0 % y choca en el 3,2 % (F_pert: 57,8 % y un tercio; planificador: 93,7 % y 0 %). Merece la pena, pero no sustituye al planificador: se queda parada donde él sabe salir. |
| **Novedades (17 nov., tres tandas)** | **El planificador decide en un tercio del tiempo sin perder ningún escenario** (de 520 a 199 ms). Prefiriendo maniobras cortas sube 2 puntos el éxito con 5 tramos o menos. **Aprendiendo mientras conduce lo que su modelo no explica recupera 3,3 de los 4,6 puntos** perdidos con ruido y dinámica desconocida (89,1 % → 92,4 %). Con 20–35 políticas da lo mismo que con 70. Aguanta otros tamaños de vehículo mejor que una política sola. No funcionaron: puntuar con el peor caso, la red destilada al volante, la prórroga del entrenamiento y el giro en bombilla. |
| **Novedades (17 nov., séptima ronda)** | **Juntando lo que funcionó** sale un planificador que completa lo mismo que el mejor modelo (92,5 % de media en seis condiciones, frente a 92,0 %), con 3 puntos más de maniobras de 5 tramos o menos, la mitad de choques y la mitad de tiempo (260 ms). No cumple del todo el criterio fijado: el tiempo queda en el 52 %. **Con un vehículo a la mitad de velocidad basta con imaginar el doble de lejos** (95,6 %); una política sola se hunde (36,6 %). La red destilada con memoria mejora en entrenamiento (87 %) pero choca más. |
| **Novedades (17 nov., fin de calle oblicuo)** | **Parcelas que no son rectangulares, medidas sin reentrenar.** El simulador admite ya filas que acaban escalonadas sobre una recta oblicua. **Hasta ±10° el mejor modelo aguanta** (91–93 %, frente al 93,5 %); con ±20° baja al 81–83 % y con ±30° al 58–72 %, sin chocar. Una política sola se hunde ya con 10° (26–47 %, chocando en la mitad o más). Para ángulos mayores hay que entrenar políticas con el ángulo variado. |
| **Novedades (17 nov., experimento 13)** | **Las parcelas oblicuas se resuelven añadiendo políticas que las hayan practicado.** Con 10 políticas entrenadas con el fin de calle entre −35° y +35° en su reserva, el planificador completa con ±20° y ±30° **11 puntos más de media** (de 58 % a 80 % con −30°, de 72 % a 82 % con +30°), sin perder nada con 0° ni con ±10° y sin chocar. Cumple el criterio fijado. Una política sola aprende algo, pero se queda en el 20–50 %. |
| **Mejor modelo (desde el 17 nov., experimento 13)** | **La octava ronda: la séptima con 10 políticas más en la reserva, entrenadas con el fin de calle oblicuo.** Con el fin de calle perpendicular rinde como la séptima: en el examen nuevo de 600 escenarios completa el **96,9 / 93,5 / 89,6 %** de las maniobras posibles (sin perturbaciones, medias y máximas) y el 91,3 % con ruido de sensores y dinámica desconocida a la vez; choca en el 0–1,5 % y decide en 210–300 ms. **Con el fin de calle a ±10°, ±20° y ±30° completa el 91–93 %, el 85–90 % y el 80–82 %** (la séptima, 91–93 / 81–83 / 58–72 %). Referencias con 0°: la séptima ronda, 96,7 / 93,5 / 89,5 %; F_pert, 58,6 / 57,8 / 53,5 %; solución clásica, 50,6 / 43,4 / 35,1 %. |
| **Novedades (25 nov.)** | **Revisión del proyecto y de lo publicado, sin entrenar nada.** El mejor modelo funciona gracias a un simulador interno escrito a mano; lo aprendido sin etiquetas apenas aporta todavía. Varias pruebas negativas (JEPA, modelo del mundo con MPPI, destilado) no eran pruebas justas de la idea, y el techo del 58 % de una política sola puede deberse a cómo se entrena. Para poder decir que se supera lo publicado faltan una solución clásica más fuerte y una prueba fuera de nuestro simulador. Se proponen seis vías hacia un modelo del mundo aprendido. |
| **Novedades (25 nov., cimientos)** | **Empezada la vía 0 (experimento 14), con los criterios fijados antes de entrenar.** Tres partes: (A) entrenar una política con las entradas y la recompensa normalizadas, normalización por capas y 4 veces más datos; (B) el planificador con candidatas clásicas en lugar de políticas aprendidas, para saber si las políticas hacen falta; (C) errores de GPS que duran, saltos y retraso. Referencia medida: una política sola completa el 56,7 ± 14,2 % en el examen nuevo. **Primer resultado (parte C):** con errores de GPS que duran, el mejor modelo vuelve a chocar (del 1 % al 2,8 %, y al 5,2 % si además hay dinámica desconocida) y pierde hasta 5 puntos: no cumple el criterio fijado. **Parte A:** las variantes originales fallan en el examen (0 % las baratas y 35 % la de 4 veces más datos, frente al 56,7 %) porque escalar las entradas por sus límites encoge las posiciones 15–20 veces. La búsqueda de ajustes, elegida con la validación, da una receta con la recompensa normalizada que iguala a la referencia (74,0 % frente a 73,8 %) y aprende antes. **Confirmada con el examen: con los datos de siempre no sube el techo** (60,5 ± 5,7 % frente a 56,7 ± 14,2 %, p = 0,45), aunque ninguna de sus 10 repeticiones se queda sin aprender. **Con 4 veces más datos sí lo sube: 70,3 ± 4,4 %** (+13,6 puntos, p = 0,015; +9,8 frente a la misma receta con los datos de siempre, p = 0,0005), choca en el 27 % de los escenarios en lugar del 42 % y mejora en todas las familias de escenarios. Se adopta como receta de entrenamiento. Cuesta unas 8 veces más cálculo y mueve el volante más bruscamente. Las dos variantes de red ancha no cumplen (0,2 % y 45,1 %). **Parte B, con examen:** las políticas aprendidas sí hacen falta. El mismo planificador con candidatas clásicas completa el 62,5 % (93,5 % el mejor modelo) y el 52,1 % con ruido y dinámica desconocida (91,3 %); el criterio pedía 10 puntos de diferencia y hay 31 y 39. No choca nunca (la clásica, en el 47 %), pero se queda parado en las maniobras con marcha atrás. Imaginar con el vehículo identificado da la seguridad; las políticas aprendidas, la destreza. |
| **Novedades (26 nov., experimento 15)** | **Políticas mejores ayudan al planificador, pero poco, y no dan un mejor modelo nuevo.** Se probaron en su reserva las políticas de la receta nueva, eligiendo la composición con un conjunto de desarrollo. Una reserva de solo 21 políticas rinde como la de 80 y decide más rápido (unos 205–230 ms). En el primer examen completó más (96,3 % frente a 93,5 %) pero chocó más en la condición más dura (3,3 % frente a 1,2 %), y no cumplió el criterio. En un examen nuevo de 1 200 escenarios esos choques no se repiten (20 escenarios frente a 19) y la mejora queda en 1–2 puntos, casi toda en maniobras largas (67 % frente a 60 %). Ninguna de las dos reservas examinadas cumple a la vez "completa más" y "no choca más": **el mejor modelo sigue siendo la octava ronda.** En el examen nuevo completa el 94,6 / 92,1 / 85,7 % (sin perturbaciones, medias y máximas) y el 89,0 % con ruido y dinámica desconocida, entre 1 y 4 puntos menos que en el anterior. |
| **Novedades (26 nov., experimento 16)** | **Empezada la vía 1 (modelo del mundo híbrido) midiendo primero su techo.** Con un modelo interno perfecto, el planificador gana 1 punto con la dinámica desconocida normal (no se distingue del azar), 3 con ×1,5 y 5,4 con ×2, y con ×2 pasa de chocar en el 4,8 % de los escenarios al 0,7 %. La corrección que el vehículo ya aprende mientras conduce está cerca de lo máximo en las condiciones de siempre; un modelo mejor se notará sobre todo en seguridad cuando el vehículo se parezca poco al previsto. Medido con el conjunto de desarrollo; el examen no se ha tocado. |
| **Novedades (26 nov., modelo híbrido)** | **Construido el modelo híbrido (parte B del experimento 16); no cumple el criterio.** Una red pequeña aprende sin etiquetas, con vehículos perturbados al azar, las funciones con las que el vehículo corrige su física mientras conduce, también para el volante y la velocidad. Ante la dinámica desconocida del examen, que no ha visto, predice la respuesta del volante con la mitad de error. En el planificador, con dinámica ×1,5 choca en el 1,7 % de los escenarios en lugar del 3,7 %, pero no completa más maniobras (ni con ×1,5 ni con ×2) y con ruido de sensores pierde 2,4 puntos. Dar incertidumbre a la corrección reduce más los choques pero cuesta entre 4 y 10 puntos de maniobras. Todo medido con el conjunto de desarrollo; el examen no se ha tocado. |
| **Novedades (26 nov., errores de GPS)** | **Dejar margen cuando la posición es dudosa no reduce los choques (parte D del experimento 16).** Se probó que el planificador imagine con posiciones ligeramente distintas (3 cm de error) y que adelante el retraso de la posición. Con errores de GPS sigue chocando en el 3–4 % de los escenarios, igual que antes, y tampoco pierde maniobras. La causa no son los saltos del GPS sino el error lento: en una calle estrecha no hay un plan con más holgura entre el que elegir. Haría falta que el vehículo viera las filas. Medido con el conjunto de desarrollo; el examen no se ha tocado. |
| **Novedades (27 nov., experimento 17)** | **Políticas entrenadas solo con maniobras largas: la mayor mejora desde el experimento 10, pendiente de un defecto.** Dos de cada tres fallos del mejor modelo eran maniobras de 4 o 5 tramos, que las políticas apenas practicaban (8 % de sus escenarios). Con 10 políticas especialistas en la reserva, en un examen nuevo de 1 200 escenarios el planificador completa el **96,2 %** con perturbaciones medias (93,0 % el mejor modelo) y el **93,4 %** con ruido de sensores y dinámica desconocida (89,3 %); entre 3 y 4,7 puntos más en las seis condiciones (p < 0,0001). **No se adopta todavía como mejor modelo:** el criterio pedía demostrar que no choca más, y en la condición más dura no queda demostrado (32 escenarios frente a 27). Los choques de más están en los escenarios imposibles (16 frente a 5 juntando las seis condiciones): donde el mejor modelo se queda parado, este lo intenta. |
| **Novedades (28 nov., tres vías)** | **Probadas las tres vías que quedaban hacia un modelo aprendido; ninguna cambia el mejor modelo, pero dos dejan resultados que importan.** (1) *Fuera de nuestro simulador* (experimento 20): con el vehículo en otro motor de física (MuJoCo, cuatro ruedas, agarre y pendiente) y sin reentrenar nada, el mejor modelo completa el 90 / 89 / 74 % según el terreno (93 % en el nuestro), pero choca en el 4–12 % de los escenarios (0,3 % en el nuestro). Sigue muy por delante de una política sola (63 %) y de la solución clásica (48 %). La corrección que aprende mientras conduce, que en nuestro simulador ayudaba, aquí resta 6 puntos. (2) *El modelo aprendido como seguridad* (experimento 18): con dinámica más fuerte de lo previsto choca en menos de la mitad de escenarios, pero con ruido de sensores pierde 2,8 puntos; no cumple. (3) *Aprender qué maniobras son posibles* (experimento 19): una red pequeña lo acierta en el 92,5 % de los casos al límite, y con ella el planificador con especialistas deja de chocar de más en los escenarios imposibles. En un examen nuevo de 1 200 escenarios completa entre 2,5 y 5,2 puntos más que el mejor modelo y choca lo mismo en conjunto (38 escenarios frente a 39), pero en la condición más dura no llega a demostrar que no choca más (límite +1,23, margen 1): según lo fijado, no se adopta. |
| **Novedades (30 nov., experimento 21)** | **Un modelo del mundo latente estándar (tipo TD-MPC2), entrenado en MuJoCo, no aprende la maniobra en la primera tanda.** Completa el 4,5 % de las maniobras posibles (la octava ronda, el 81 %; una política PPO afinada en la misma física, el 56 %) y choca en el 17 %. Imaginar sí le aporta frente a su política sola. Por dentro, el modelo no predice el movimiento a 0,1 s ni prevé los choques y las llegadas. **Con la única segunda tanda que admitía el plan (decidir cada 0,5 s, predecir el cambio y dar más peso a los finales) sí aprende: 70 % y 21 % de choques.** Es el mejor modelo aprendido de principio a fin en MuJoCo, pero queda 11–17 puntos por debajo del planificador con el modelo a mano y choca más del doble. Imaginar al conducir no le aporta: su política sola completa el 73 %. |
| **Novedades (1 dic., experimento 22)** | **El modelo latente a tamaño completo, entrenado con tarjeta gráfica (A100), no mejora al pequeño.** El CESGA sí permite usar tarjeta gráfica y el entrenamiento se adaptó. A igual tiempo de reloj, el modelo grande completa el 68,8 % (el pequeño, 72,7 %; el planificador con el modelo a mano, 81–87 %) y choca en el 19,6 %. Imaginar al conducir le resta 6,5 puntos. Como el pequeño, en viñedos conocidos supera al modelo a mano (93 % frente a 80–86 %) y en viñedos no vistos se hunde (46 % frente a 94–98 %). El límite no parece el tamaño de la red, sino la variedad de viñedos del entrenamiento. |
| **Novedades (2 dic., experimento 23)** | **El modelo latente, entrenado también con saltos de 5 y 6 calles, supera a la octava ronda en la otra física (conjunto de desarrollo).** Su fallo en viñedos no vistos era una sola cosa: saltar más calles de las que había practicado. Con una biblioteca de entrenamiento de 1 a 6 calles y nada más cambiado, en esos escenarios pasa del 15,7 % al 97,9 %, y en conjunto completa el **89,1 %** (el anterior, 72,7 %; la octava ronda, 81,2 %; sin su corrección aprendida, 87,0 %) chocando en el 6,2 %. No es una comparación entre iguales (el modelo latente se entrena en esa física y recibe los datos reales del vehículo) y la idea salió del mismo conjunto: **Confirmado en un examen sin usar (1 200 escenarios): 87,1 % frente al 81,0 % de la octava ronda, chocando menos (5,9 % frente a 9,0 %).** |
| **Novedades (2 dic., experimento 24)** | **Sin los datos reales del vehículo, el modelo latente vuelve a quedar por debajo de la octava ronda.** Recibiendo el vehículo que estima mientras conduce (el mismo filtro de la octava ronda) completa el 74,3 % y choca en el 18,2 % (con los datos reales, 89,1 % y 6,2 %; la octava ronda, 81,2 % y 8,6 %). Estimar sirve, 12 puntos mejor que no saber nada, pero el modelo tolera mal el error, que está casi todo en la distancia entre ejes. Con ruido de sensores, en cambio, casi no pierde (89,8 %): pista de un arreglo en el filtro, sin comprobar. De paso: en ninguna versión la dinámica cambia a mitad de maniobra. |
| **Novedades (2 dic., experimento 25)** | **Entrenado con el vehículo estimado, el modelo latente iguala a la octava ronda en maniobras, pero choca más.** Entrenarlo viendo la estimación en lugar del valor real recupera 12 de los 15 puntos perdidos en el experimento 24. En el conjunto de desarrollo superaba a la octava ronda (86,4 % frente a 81,2 %), pero en un examen nuevo de 1 200 escenarios no se confirma: 85,4 % frente a 83,8 %, que no se distingue del azar, chocando en el 13,2 % frente al 8,2 %. Las tres repeticiones dan resultados distintos (81–91 %). La octava ronda sigue siendo el mejor modelo. |
| **Novedades (3 dic., experimento 26)** | **Las políticas del modelo latente, metidas en el planificador de la octava ronda, completan 8 puntos más de maniobras en la otra física, pero no se adoptan porque chocan algo más.** Sin entrenar nada, se añadieron las 3 políticas latentes a las 80 entre las que elige el planificador. Sobre la versión sin corrección aprendida, en un examen nuevo (`eval_set_v7`): 90,6 % de maniobras completadas frente a 82,9 % de la octava ronda, con choques en el 9,8 % de los escenarios frente al 8,1 %. La regla fijada antes pedía no chocar más: no confirmado. Frente a la versión sin corrección sí mejora en los dos conjuntos (+4,4 y +4,6 puntos) sin que se distingan más choques. El exceso de choques está en los escenarios al límite de lo posible. Dar más margen al filtro que estima el vehículo no aportó nada. La octava ronda sigue siendo el mejor modelo. |
| **Novedades (3 dic., experimento 27)** | **Un modelo del mundo aprendido supera por primera vez a la octava ronda en un examen nuevo, en maniobras y en choques a la vez (en la otra física).** Tres modelos latentes juntos: cada medio segundo cada uno propone una orden, los tres puntúan las propuestas imaginando 5 segundos con lo que aprendieron, y se ejecuta la mejor. Si la nota es mala, el vehículo no arranca o abandona. No usa el simulador escrito a mano. En `eval_set_v8`: 89,3 % de maniobras completadas frente a 82,1 % de la octava ronda, con choques en el 6,8 % de los escenarios frente al 8,9 %, y 54 ms por decisión frente a 206. Cautelas: entrenado y medido solo en MuJoCo (la octava ronda no la ha visto), no medido en el simulador propio, y el filtro que estima el vehículo sigue escrito a mano. En las maniobras imposibles aún choca más (21 % frente a 12 %). La octava ronda sigue siendo el modelo adoptado hasta medirlo en el simulador propio. |
| **Novedades (9 dic., experimento 31)** | **La memoria del modelo del mundo, entrenada con ruido de sensores, ya aguanta el ruido, y el conjunto queda confirmado en un examen nuevo.** Los tres modelos juntos, con la regla de parar y sin el filtro escrito a mano: sin ruido completan el 92,1 % de las maniobras (5,8 % de choques) frente al 89,5 % (7,2 %) del mejor modelo con filtro y al 83,1 % (8,3 %) de la octava ronda; con ruido, 95,0 % (3,2 %) frente a 92,6 % (4,1 %) y 92,0 % (2,8 %). El modelo anterior con memoria caía al 49 % con ruido. **Punto débil: cuando la maniobra es imposible lo intenta y choca más** (19–28 % de esos casos, frente al 6–11 % de la octava ronda). Además, el ruido probado es el más sencillo y todo está medido solo en MuJoCo. La octava ronda sigue siendo el modelo adoptado. |
| **Novedades (9 dic., experimento 32)** | **Entrenar el modelo del mundo sin el camino guía del planificador clásico no sale igual:** el modelo que no usa nada del planificador completa el 81,8 % de las maniobras frente al 89,1 % del que sí lo usa. Aprende a conducir, pero el resultado depende mucho de la repetición (del 70 al 88 %, frente al 86–89 % con camino guía). La pieza que más cuesta quitar es el premio por seguir el camino, no las salidas a mitad de maniobra, al revés de lo previsto. Los siguientes modelos se siguen entrenando con el camino guía. |
| **Novedades (9 dic., experimento 33)** | **El modelo del mundo ya sabe parar en las maniobras imposibles, sin entrenar nada, y queda confirmado en un examen nuevo.** Los modelos ya imaginaban los 5 segundos siguientes; ahora, si 2 de los 3 imaginan que la mejor orden acaba en choque, el vehículo para. Con esa regla choca en el 12,1 % de las maniobras imposibles frente al 29,8 % de la regla anterior, completando las mismas maniobras (91,7 % sin ruido y 94,6 % con ruido). Sigue sustituyendo al mejor modelo con filtro (experimento 27), que choca en el 21,4 %. Frente a la octava ronda completa más maniobras (91,7 frente a 83,3 % sin ruido), y en las imposibles choca algo más (12,1 frente a 8,1 %) sin que la diferencia sea significativa. **La octava ronda sigue siendo el modelo adoptado:** todo está medido solo en MuJoCo. Detalle en `experiments/33_latente_parar/README.md`. |
| **Novedades (9 dic., experimento 34)** | **El modelo del mundo aguanta fallos de actuadores y barro que no ha visto, y cae en una pendiente fuerte; reajustarlo con conducción grabada no lo arregla.** En tres físicas nuevas completa el 91,6 % (actuadores), el 94,8 % (barro) y el 82,3 % (ladera), frente al 93,3 % en campo; la octava ronda pierde más en las tres. En la ladera, reajustar con 10 minutos a 3 horas de registros no cumple la regla fijada: o no cambia nada o choca más en campo. Una comprobación posterior muestra que lo que falla en la ladera es la regla de parar, que abandona maniobras que el modelo sabe hacer (sin ella completa el 90,9 %). Medido por primera vez en el simulador propio, empata con la octava ronda en maniobras (92,4 frente a 93,1 %) pero choca más. No se adopta nada. |
| **Novedades (9 dic., experimento 35)** | **Recalibrar el aviso de choque en un terreno nuevo no funciona: se recuperan las maniobras pero se pierde la protección.** Con 30 minutos o 3 horas de maniobras de calibración en la pendiente, la regla recalibrada completa el 88–90 % de las maniobras posibles (frente al 82,3 % con la regla de campo), pero en las imposibles vuelve a chocar como si no hubiera regla (33–40 % frente a 12,7 %). Ninguna de las cuatro formas cumple la regla fijada. La causa: en la pendiente el modelo imagina choques tanto en las maniobras que saldrán bien como en las que saldrán mal, y ningún umbral lo arregla. No se adopta nada. |
| **Novedades (8 dic., experimento 30)** | **Un modelo del mundo que ve el viñedo en un mapa, en lugar de recibir 3 números, conduce mejor en lo que ha practicado** (87,5 % frente a 72,9 % en viñedos rectos y 83,4 % frente a 70,9 % con el fin de calle oblicuo, con la mitad de choques) **y en una cabecera en cuña que nadie había visto** (86,1 % frente a 68,9 %). **Pero con las paredes laterales más cerca se viene abajo** (1 %): las ve y las evita, pero no sabe terminar la maniobra. El mapa pasa a ser la entrada del viñedo en el siguiente modelo; para que aguante formas nuevas habrá que entrenarlo con más variedad. Solo en MuJoCo y con un mapa ideal. |
| **Novedades (8 dic., experimento 29)** | **Un modelo del mundo con memoria identifica el vehículo él solo, sin el filtro escrito a mano:** completa el 89,1 % frente al 86,4 % con el filtro y no choca más; los tres modelos juntos igualan al mejor del experimento 27 (91,4 % y 5,0 % de choques). **Pero con ruido de sensores se viene abajo** (49 % con la regla de parar), así que no se puede adoptar hasta entrenarlo con ruido. **Confirmado en un examen nuevo** (90,8 % y 5,1 % de choques, frente a 91,1 % y 6,1 % con el filtro y 84,2 % y 7,9 % de la octava ronda). |
| **Novedades (7 dic., experimento 28)** | **Entrenar los modelos del mundo viendo maniobras imposibles les enseña a reconocerlas** (chocan en el 7 % de los imposibles, frente al 22 % del experimento 27), **pero completan menos maniobras posibles** (88,9 % frente a 91,8 %) y en total chocan lo mismo. No mejora al experimento 27: no hay candidato y el modelo adoptado no cambia. |
| **Lo siguiente** | Por decidir con los directores: si el criterio de seguridad con el que se adopta un modelo nuevo debe exigirse en la condición más dura por separado con 1 200 escenarios, porque dos candidatos seguidos (experimentos 17 y 19) completan 3–5 puntos más y se quedan fuera por 4 choques que no se distinguen del azar. En lo técnico: entender por qué la corrección aprendida perjudica en la otra física, y construir ahí el modelo aprendido, que es donde por fin tiene margen (hasta 20 puntos y 12 de choques en terreno difícil). |

<p align="center">
  <img src="media/step_A_scene.gif" alt="El vehículo sale de una calle, maniobra en la cabecera en tres tramos y entra en la calle siguiente" width="260">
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
  <img src="media/dr_scenarios.png" alt="Cuatro escenarios distintos de viñedo y vehículo" width="760">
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
  <img src="media/step_A.gif" alt="Maniobra con gráficas de velocidad, volante y marcha" width="720">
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
  <img src="media/exam_A_nominal_failure.gif" alt="Escenario de entrenamiento con un pequeño desvío inicial: entra torcido en la calle de destino y choca" width="250">
  &nbsp;&nbsp;
  <img src="media/exam_A_id_failure.gif" alt="Destino a dos calles: repite la maniobra del entrenamiento y acaba frente a la calle equivocada" width="250">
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
  <img src="media/exam_B_id_success.gif" alt="Paso B: destino a dos calles, adapta el giro y entra recto" width="250">
  &nbsp;&nbsp;
  <img src="media/exam_B_narrow_alley_failure.gif" alt="Paso B: calle estrecha de 2,05 m, llega torcido y toca la fila" width="250">
</p>
<p align="center"><sub>Izquierda: destino a dos calles; B adapta el giro (A repetía siempre el mismo). Derecha: calle de 2,05 m; llega en ángulo y toca la fila al entrar.</sub></p>

**Qué maniobras hace.** La misma política elige maniobras muy distintas según el viñedo, sin que nadie le diga cómo es:

<p align="center">
  <img src="media/gallery_B.gif" alt="Seis maniobras distintas del paso B según la cabecera, la separación y la calle de destino" width="760">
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
  <img src="media/gallery_C.gif" alt="Seis vehículos distintos, cada uno con un dibujo y un color, haciendo el mismo cambio de calle" width="760">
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

### 13 de noviembre: ver al mejor modelo, material para la memoria y el giro "en bombilla"

> **En breve:** se grabaron dos animaciones del mejor modelo y se preparó el material de resultados para la memoria. Además se vio que **el modelo nunca da la vuelta "en bombilla"** (solo hacia delante, abriéndose antes hacia el lado contrario): siempre retrocede, y en cabeceras profundas eso le cuesta hasta el doble de tiempo.

**1. Dos animaciones del mejor modelo** (experimento 10, quinta ronda, perturbaciones medias).

- **Qué arregla cada mejora.** Cuatro escenarios del examen; cada columna es una etapa desde F_pert. Los 20 episodios se volvieron a ejecutar y dan lo mismo que en el examen.

| Escenario | F_pert | + imaginar 10 políticas | + 70 políticas | + vehículo identificado | + retroceder y reintentar |
|---|---|---|---|---|---|
| 0 | choca | ✔ | ✔ | ✔ | ✔ |
| 41 | choca | choca | ✔ | ✔ | ✔ |
| 133 (vehículo nuevo) | choca | choca | choca | ✔ | ✔ |
| 43 | choca | choca | choca | se queda sin tiempo | ✔ |

<p align="center">
  <img src="media/rollout_improvements.gif" alt="Cuatro escenarios del examen; en cada columna, una etapa de mejora desde F_pert hasta el mejor modelo" width="760">
</p>
<p align="center"><sub>Color del trazo: azul, la política propia; morado, otra de la reserva; rojo, parado; naranja, retrocediendo para reintentar. El recuadro discontinuo marca el objetivo.</sub></p>

- **Maniobras muy distintas según el viñedo y el vehículo.** Nueve escenarios del examen elegidos para ser lo más distintos posible; en todos completa la maniobra. Van desde un solo arco en 12 s (cabecera de 3,9 m con un vehículo ágil) hasta 9 tramos en 46 s (cabecera de 5,5 m con un vehículo de 4,6 m de radio de giro).

<p align="center">
  <img src="media/rollout_gallery.gif" alt="Nueve maniobras del mejor modelo en viñedos y vehículos muy distintos" width="760">
</p>

Las dos se generan con `experiments/10_rollout/visualizar.py`.

**2. Material para la memoria.** En `docs/overleaf/` queda una sección de resultados muy escueta (`resultados.tex`, con 15 tablas y 9 figuras), una explicación del trabajo (`explicacion.tex`) y 11 figuras. Las gráficas del experimento 10 se calculan de los resultados de las 10 repeticiones con `scripts/overleaf_figuras.py`. Una primera versión de la sección de resultados ya está subida a Overleaf y compila; ese día quedó pendiente subir la explicación, la última versión de los resultados y una figura.

**3. Dar la vuelta "en bombilla" o con marcha atrás.**

- **Dos formas de dar la vuelta cuando no cabe un arco simple:**
  - **En bombilla** (*bulb turn*): solo hacia delante. El vehículo se abre primero hacia el lado contrario y después gira, dibujando una bombilla.
  - **Con marcha atrás** (*fishtail*): avanza, retrocede y vuelve a avanzar. Es lo que hace siempre nuestro modelo.
- **Cuándo es posible la bombilla:**
  - la calle de destino está a menos de dos veces el radio de giro mínimo (si está más lejos, basta un arco simple);
  - y la cabecera es profunda: unos dos radios más el largo del vehículo.

  En el examen esto pasa en 13 escenarios.
- **Comparación en dos de ellos**, sin perturbaciones:

| Escenario | Cabecera | Salto a la calle de destino | Radio de giro | Mejor modelo (marcha atrás) | En bombilla (camino planificado) |
|---|---|---|---|---|---|
| 182 | 12,5 m | 2,5 m | 1,9 m | 27,6 s, 3 tramos | unos 13 s |
| 134 | 6,8 m | 4,3 m (2 calles) | 2,3 m | 20,0 s, 3 tramos | unos 13 s |

<p align="center">
  <img src="media/bulb_vs_fishtail.gif" alt="A la izquierda, el mejor modelo con marcha atrás; a la derecha, el giro en bombilla planificado solo hacia delante" width="620">
</p>

- **Los 13 s son una cota optimista.** La parte derecha no es el vehículo conduciendo, sino el camino del planificador recorrido a velocidad máxima: respeta el radio de giro, pero no el retardo de la dirección. Cuando la solución clásica intentó conducirlo, falló: en el 182 se salió por el lateral y en el 134 no logró entrar en la calle.
- **Por qué importa.** Cada cambio de marcha cuesta tiempo (en el Twizy, parar y esperar 1 s). En cabeceras profundas el modelo tarda hasta el doble de lo necesario.
- **Explicación que se dio ese día** *(corregida el 17 de noviembre)*: que la recompensa premia acercarse en línea recta al objetivo, y la bombilla exige alejarse primero.
- **Código:** la solución clásica admite ahora un límite de tramos (por defecto 5, así que nada de lo anterior cambia); con 1 planifica solo hacia delante. La comparación se genera con `experiments/10_rollout/bulb.py`.

### 17 de noviembre: revisión completa del proyecto

> **En breve:** se revisó todo el código y el examen para ver qué falta para que el modelo valga en cualquier viñedo y con cualquier vehículo. Han salido **dos fallos de código** y **varios límites en lo que el examen demuestra**: solo hay giros a derechas, los sensores son perfectos y las perturbaciones son de la misma familia que el modelo ya conoce. **No se ha corregido ni entrenado nada todavía.**

**Por qué.** El mejor modelo completa el 95 / 92 / 87,5 % de las maniobras posibles. Antes de seguir mejorándolo conviene saber cuánto de eso se sostendría fuera de este simulador, y qué partes del sistema están hechas a medida del viñedo y del vehículo actuales.

**Cómo.** Se leyeron el código completo, este informe y los resultados guardados. Lo marcado como "comprobado" se ejecutó o se leyó en los resultados; el resto sale de leer el código. Las 52 pruebas automáticas pasan.

**1. Dos fallos de código (comprobados).**

- **La semilla del entorno se ignora.** La función que construye el simulador recibe una semilla y no la usa. Cuatro simuladores creados con la semilla 0 empezaron por escenarios distintos (472, 174, 723 y 1347).
  - Afecta al menos a las evaluaciones que se hacen durante el entrenamiento y a la recogida de datos del alumno F: repetir un entrenamiento con la misma semilla no da el mismo resultado.
  - **No afecta al examen**, que fija su propia semilla en cada escenario.
- **"La mejor" política se elige con muy poca muestra.** Durante el entrenamiento, la política se evalúa más de cien veces, cada vez en 20 escenarios al azar distintos, y se guarda la que saca más recompensa. Con tan pocos escenarios gana en parte la que tuvo más suerte. Todos los oráculos, y por tanto las 70 políticas de la reserva, salen de ahí. No se ha medido cuánto cambia el resultado.

**2. Lo que el examen no demuestra.**

| Límite | Qué pasa | Estado |
|---|---|---|
| **Solo giros a derechas** | La calle de destino está siempre a la derecha. Nunca se ha entrenado ni examinado un giro a izquierdas, y en un viñedo real se alternan. | Comprobado |
| **Sensores perfectos** | La posición, el rumbo, la velocidad y el volante que recibe el modelo son exactos. El filtro que identifica el vehículo tolera errores de 6 mm y 0,09° por paso; un GPS real se equivoca en centímetros. | Leído en el código; el efecto no se ha medido |
| **Perturbaciones conocidas** | El filtro usa las mismas ecuaciones y los mismos efectos (deslizamiento, holgura, retardo…) que el simulador que los genera. El 87,5 % con perturbaciones máximas mide lo bien que identifica efectos que ya conoce, no su resistencia a uno desconocido. | Leído en el código |
| **Éxito = llegar, no seguir** | La maniobra se da por buena al llegar a 0,30 m y 10° del objetivo, a cualquier velocidad. En las calles más estrechas del examen quedan 6 cm a cada lado: entrar 10° torcido es chocar un metro después. | Holgura comprobada |
| **Vehículos del mismo tamaño** | La anchura, los voladizos, la velocidad máxima y el tiempo de cambio de marcha tienen un único valor en los 300 escenarios. | Comprobado |
| **"Imposible" con 5 tramos** | El mejor modelo completa 5 de los 29 escenarios "imposibles" con 7–9 tramos (sin perturbaciones, repetición 0). Eso no cuenta como acierto ni como fallo. | Comprobado |
| **Examen reutilizado** | Los mismos 300 escenarios se han usado en unas diez tandas de experimentos. Los ajustes se eligieron con escenarios de entrenamiento, pero las cifras finales pedirían un examen nuevo. | — |

Otro detalle: al oráculo se le recortan los datos del vehículo cuando salen del rango de entrenamiento (decisión del 4 de noviembre), pero el filtro pasa los suyos sin recortar a esas mismas políticas.

**3. Lo que está hecho a medida en el simulador.**

- **El viñedo es un rectángulo descrito por 3 números** (separación, cabecera y calles hasta el destino), con filas rectas y paralelas, y **paredes artificiales a 2 m** a cada lado de la maniobra.
- **El modelo no "ve" obstáculos.** Recibe su posición en coordenadas fijas del viñedo y, como mucho, esos 3 números. No sirve tal cual para una cabecera irregular, filas oblicuas o un poste.
- **Un único tipo de vehículo:** dirección delantera, como un coche. No hay vehículos articulados, de orugas ni con apero.
- **La decisión final lleva muchas piezas a mano:** 70 políticas, 6 maniobras de marcha atrás fijadas a mano y una puntuación fijada a mano, a unos 460 ms por decisión.

**4. Corrección sobre el giro en bombilla del 13 de noviembre.**

- **La explicación de aquel día no es correcta.** Desde el intento 3 del 19–21 de octubre, la recompensa de B–F premia avanzar por el camino guía, no acercarse al objetivo.
- **Las paredes laterales sí estorban** (comprobado). En el escenario 182, el camino solo hacia delante pasa a 2 cm de la pared derecha. Con las paredes a 6 m en vez de a 2 m, el planificador se abre 2,14 m a la izquierda, más allá de donde estaba la pared. Encaja con que la solución clásica "se saliera por el lateral" al intentar conducirlo. En el escenario 134 las paredes no cambian nada.
- **Las guías casi nunca enseñan una bombilla** (hipótesis). Solo 104 de las 1.936 guías de la biblioteca se abren más de medio metro hacia el lado contrario. Es una hipótesis y no una causa demostrada, porque el 11 de noviembre se vio que la política no sigue la guía de cerca.

**5. Propuestas, ninguna empezada.**

Primero, lo barato, que dice cuánto del 95 % se sostiene:
- corregir los dos fallos de código;
- un **examen de robustez**: ruido en los sensores, giros a izquierdas (basta reflejar el escenario como en un espejo), perturbaciones de una familia que el filtro no conozca, y dar la maniobra por buena solo si el vehículo avanza unos metros dentro de la calle;
- un examen nuevo y mayor para las cifras finales.

Después, cambios de diseño para generalizar:
1. **Que el modelo perciba su entorno:** el objetivo visto desde el vehículo y los obstáculos cercanos como distancias medidas alrededor. La misma red valdría para cualquier mapa. Riesgo conocido: ampliar la entrada ya salió mal dos veces (D con memoria se quedó en un 4 % y la red 4 veces más ancha perdió 11 puntos), así que haría falta un codificador y más pasos de entrenamiento.
2. **Describir el vehículo sin unidades:** medir las distancias en radios de giro y las velocidades como fracción de la máxima, para que una política sirva para tamaños distintos.
3. **Destilar el planificador en una sola red** (la idea 3 del 11 de noviembre, que quedó sin hacer): una política aprende a imitar lo que decide el planificador. Quita las 70 políticas y los 460 ms.
4. **Identificar el vehículo sin lista cerrada de efectos:** el modelo de bicicleta más una red pequeña que aprende lo que ese modelo no explica, a partir del error al predecir el movimiento, sin etiquetas.
5. **Aprender sin camino guía:** dar por objetivo cualquier postura a la que el vehículo haya llegado, de modo que cada intento enseña algo.
6. **Un coste a largo plazo aprendido** para planificar, que es lo que le faltó a MPPI el 10 de noviembre.

### 17 de noviembre (continuación): correcciones, examen de robustez y destilado del planificador

> **En breve:** están corregidos los dos fallos de código, y el simulador y el examen ya pueden medir lo que faltaba: giros a izquierdas, ruido en los sensores, dinámica que nadie conoce y si el vehículo puede seguir por la calle. Hay un examen nuevo de 600 escenarios y está escrito el destilado del planificador en una sola red. Los resultados están en la entrada siguiente.

**1. Los dos fallos, corregidos.**
- **Semilla.** El simulador usa ahora la semilla que recibe al construirse.
- **Elección de "la mejor" política.** Antes: 20 escenarios al azar, distintos cada vez. Ahora:
  - 200 escenarios de la biblioteca **apartados del entrenamiento**, siempre los mismos, con la misma salida y las mismas perturbaciones;
  - se evalúa cada 320.000 pasos y al terminar;
  - gana la política que completa más maniobras (a igualdad, la de más recompensa).
- **Qué no cambia:** las políticas ya entrenadas. El arreglo solo se nota al entrenar de nuevo.

**2. Lo que el simulador y el examen miden ahora.** Todo está apagado por defecto: con todo a cero, el simulador da exactamente los mismos resultados que antes (comprobado en las pruebas automáticas, que pasan de 52 a 63).

| Qué | Cómo se ha hecho |
|---|---|
| **Giros a izquierdas** | El vehículo y el viñedo son simétricos, así que un giro a izquierdas es el reflejo en un espejo de uno a derechas. El escenario lleva una marca y el simulador cambia de lado lo que tiene lado (por ejemplo, unas ruedas descentradas). Sin nada con lado, el resultado es idéntico al del giro a derechas. |
| **Ruido en los sensores** | La posición, el rumbo, la velocidad y el volante que recibe el modelo llevan ruido: 2 cm, 0,3°, 0,02 m/s y 0,3° (provisional; el Twizy lleva un GPS de doble antena). El planificador, el filtro y la solución clásica ya no leen el estado exacto. |
| **Filtro recalibrado** | El filtro compara cada medida con la anterior. Ahora se le dice cuánto ruido tienen los sensores, para que no lo confunda con el vehículo. No hay nada ajustado a mano. |
| **Dinámica que nadie conoce** | Seis efectos nuevos que ni el entrenamiento ni el filtro conocen: ruedas descentradas, volante que gira despacio, tope de giro más corto a un lado, avanzar más de lo que marcan las ruedas, deriva lateral cuesta abajo y sacudidas del rumbo por el terreno. Magnitudes provisionales. |
| **Seguir por la calle** | Tras llegar, un seguidor de hilera sencillo toma el control y debe avanzar 3 m calle adentro sin tocar. Es una columna aparte: el éxito de siempre no cambia. |
| **Límite de 5 tramos** | El examen da también las maniobras completadas con 5 tramos o menos. |
| **Recorte del oráculo** | Ahora es una opción. Se está comparando el oráculo con y sin recorte para elegir una sola convención. |

**3. Un examen nuevo: 600 escenarios** (`eval_set_v2`), el doble que el anterior y con la mitad de los giros a izquierdas. El examen de 300 queda para comparar con lo ya publicado en este informe.

**4. Examen de robustez (experimento 11).** Protocolo fijado antes de examinar:
- **Cuatro condiciones** sobre el examen nuevo, con perturbaciones medias: sin nada más, con ruido de sensores, con dinámica desconocida y con las dos cosas.
- **Tres modelos:** el mejor modelo, F_pert y la solución clásica.
- **Criterio:** el resultado "se sostiene" en una condición si el mejor modelo pierde menos de 5 puntos respecto a la primera y sigue por encima de F_pert.

**5. Destilar el planificador en una sola red (experimento 12).**
- **La idea.** El mejor modelo necesita 70 políticas y unos 460 ms por decisión. Una sola red aprende a imitar lo que él decide: recibe lo mismo que una política de la reserva y aprende la orden que daría el planificador.
- **Cómo aprende.** Primero copia al planificador mientras este conduce. Después conduce la red, y el planificador le va diciendo qué habría hecho él en cada momento. Así la red aprende a salir de sus propios errores.
- **Al conducir sola** no imagina nada: el filtro identifica el vehículo y la red decide.
- **Criterio, fijado antes de entrenar** (400 escenarios de entrenamiento, perturbaciones medias; ahí F_pert completa el 70 % y el planificador el 93 %): merece la pena si la red sola supera a F_pert por 10 puntos, y sustituye al planificador si además queda a menos de 5 puntos de él.

**Primer dato, de comprobación** (48 escenarios de entrenamiento, perturbaciones medias, sin ruido): el mejor modelo completa el 93,8 %, lo mismo que antes de los cambios, y en el 91,7 % puede además seguir 3 m por la calle. Una de las 45 llegadas toca una fila al continuar.

**Tres resultados que ya han llegado** (calculados en el portátil):

- **El examen nuevo está construido:** 600 escenarios, ninguno repetido del anterior. 541 son posibles y 59 imposibles; 314 tienen el giro a izquierdas.
- **El filtro con ruido de sensores** (48 escenarios de entrenamiento, perturbaciones medias; muestra pequeña, solo indicativa):

  | Condición | Completadas | Choques | Error del filtro al estimar el vehículo |
  |---|---|---|---|
  | Sin ruido | 93,8 % | 0 de 48 | 0,025 |
  | Con ruido, filtro sin recalibrar | 91,7 % | 3 de 48 | 0,057 |
  | Con ruido, filtro recalibrado | 93,8 % | 1 de 48 | 0,036 |

  El ruido afecta menos de lo previsto: el error del filtro se duplica y aparecen choques, pero sigue funcionando. Recalibrado recupera casi todo. Según la regla fijada, el examen usa el filtro recalibrado.
- **El recorte del oráculo se queda.** Oráculo E_pert en el examen de 300, sin perturbaciones, 10 repeticiones:

  | Situación | Con recorte | Sin recorte | Diferencia |
  |---|---|---|---|
  | Vehículos fuera de rango | 54,9 % | 51,1 % | −3,9 (p = 0,003; empeoran 8 de 10 repeticiones) |
  | Viñedo y vehículo fuera de rango | 51,5 % | 49,2 % | −2,3 (p = 0,07) |
  | Viñedos fuera de rango | 53,2 % | 56,3 % | +3,1 (p = 0,18, no significativo) |
  | Resto | igual | igual | 0 |

  - **Corrige lo que se propuso en la revisión** ("una sola convención, sin recorte"): las políticas se equivocan más con valores del vehículo que nunca vieron. La decisión del 4 de noviembre era correcta.
  - **¿Y en el mejor modelo? No cambia nada.** El mejor modelo pasa a las políticas el vehículo que estima el filtro *sin* recortar. Se probó a recortarlo en los 120 escenarios con vehículo fuera de rango del examen antiguo (perturbaciones medias; en la biblioteca de entrenamiento no hay vehículos así): completa el 91,5 % de las maniobras posibles con recorte y sin él, y en los mismos escenarios. No se adopta. Tiene sentido: el planificador prueba 70 políticas antes de elegir, así que depende menos de cómo recibe el dato cada una.
  - **Comprobación de paso:** sin recorte, los 117 escenarios posibles dan exactamente el mismo resultado que el 12 de noviembre. Los cambios de hoy no han alterado el comportamiento del mejor modelo.

**Lanzado en el superordenador** (resultados, en la entrada siguiente):
- **Examen de robustez:** las cuatro condiciones del protocolo y cuatro secundarias (el examen nuevo sin perturbaciones y con las máximas, para comparar con las cifras del examen antiguo; el doble de ruido; la mitad de dinámica desconocida), para el mejor modelo, F_pert y la solución clásica.
- **Destilado:** dos redes, una de 256 neuronas por capa y otra de 64 (como las de la reserva), con 4 rondas de 1.500 maniobras. Al terminar, cada una pasa el examen de robustez.
- **La prueba del recorte** en el mejor modelo.
- **Reentrenar con las correcciones:** el oráculo E_pert y su alumno, 10 repeticiones (`E_pert_val`, `F_pert_val`), para medir cuánto cambia el resultado con la nueva elección de "la mejor" política.
- **Exploratorio:** lo mismo entrenando además con ruido de sensores (`E_pert_ruido`, `F_pert_ruido`), por si el ruido cuesta maniobras y se arregla entrenando con él.

### 17 de noviembre: resultados del examen de robustez

> **En breve:** en el examen nuevo de 600 escenarios, el mejor modelo completa el **97,6 / 93,7 / 89,5 %** de las maniobras posibles (sin perturbaciones, con las medias y con las máximas), algo por encima de las cifras del examen antiguo y **sin un solo choque**. Con ruido en los sensores pierde 1,5 puntos; con dinámica que nadie conoce, 3,5; con las dos cosas, 4,6, y los choques pasan de 0 al 3,8 %. **Cumple el criterio fijado en las tres condiciones**, la última por poco. Reentrenar con las correcciones de código no cambia el resultado.

**1. Las cifras se repiten en un examen nuevo.** Maniobras posibles completadas (541 posibles de 600 escenarios, ninguno usado antes):

| Perturbaciones | Mejor modelo: examen antiguo → **nuevo** | Choques | F_pert (10 repeticiones) | Clásica (vehículo medio) |
|---|---|---|---|---|
| Ninguna | 95 % → **97,6 %** | 0 de 600 | 58,6 ± 11,4 % | 50,6 % |
| Medias | 92 % → **93,7 %** | 0 de 600 | 57,8 ± 10,7 % | 43,4 % |
| Máximas | 87,5 % → **89,5 %** | 0 de 600 | 53,5 ± 9,6 % | 35,1 % |

<sub>F_pert también da en el examen nuevo lo mismo que en el antiguo (58 / 58 / 53 %).</sub>

- El examen antiguo se había usado en unas diez tandas; que el nuevo dé lo mismo o algo más indica que **el resultado no estaba ajustado a aquel examen**.
- En los 59 escenarios imposibles no choca nunca.

**2. Examen de robustez** (perturbaciones medias; mejor modelo):

| Condición | Completadas | Pierde / gana frente a la primera | Choques (sobre 600) |
|---|---|---|---|
| Sin nada más | **93,7 %** | – | 0 % |
| + ruido de sensores | 92,2 % | 16 / 8 (p = 0,15) | 1,0 % |
| + dinámica que nadie conoce | 90,2 % | 22 / 3 (p = 0,0002) | 2,0 % |
| + las dos cosas | **89,1 %** | 31 / 6 (p = 0,00004) | 3,8 % |

- **Criterio fijado de antemano:** perder menos de 5 puntos y seguir por encima de F_pert. **Se cumple en las tres** (pierde 1,5, 3,5 y 4,6 puntos; F_pert se queda entre el 55 % y el 59 % de media).
- **Pero no sale gratis.** La caída con dinámica desconocida es real (no se debe al azar), y con las dos cosas el vehículo choca en 23 de 600 escenarios, cuando sin ellas no chocaba en ninguno.
- **El ruido de sensores, solo, apenas afecta.** Con el doble de ruido del que se le dice al filtro completa el 90,6 % y choca en el 2,3 %.
- **Con la mitad de dinámica desconocida no pierde nada** (93,7 %).
- **Referencias en las mismas condiciones:** F_pert (10 repeticiones) completa el 57,8 / 58,7 / 54,5 / 55,5 % y choca en un tercio de los escenarios; la clásica completa el 42–43 % y choca en casi la mitad.
- **A una política sola el ruido de sensores no le cuesta nada** (57,8 % → 58,7 %); la dinámica desconocida le cuesta unos 3 puntos, parecido al mejor modelo.

**3. Giros a izquierdas: sin diferencia.** Con dinámica desconocida, completa el 89,4 % de los giros a izquierdas y el 91,1 % de los giros a derechas. Esa diferencia de 1,7 puntos ya estaba sin dinámica desconocida (92,9 % y 94,6 %): se debe a que son escenarios distintos, no al lado del giro.

**4. Lo que enseñan las columnas nuevas** (mejor modelo):

| Perturbaciones | Completadas | …con 5 tramos o menos | …y puede seguir 3 m por la calle |
|---|---|---|---|
| Ninguna | 97,6 % | 92,1 % | 96,9 % |
| Medias | 93,7 % | 87,4 % | 92,6 % |
| Máximas | 89,5 % | 82,8 % | 88,0 % |

- **Unos 6 puntos del resultado son maniobras de más de 5 tramos**, es decir, más largas de lo que el propio examen considera aceptable.
- **Seguir por la calle cuesta solo 1 punto:** de las maniobras que llegan, casi todas pueden continuar. El temor de que "llegar torcido" inflara el resultado no se confirma.
- **Completa algunos escenarios "imposibles"** (15, 8 y 2 de los 59, según el nivel), siempre con más de 5 tramos.

**5. Dónde falla.**
- **Casos al límite de lo posible:** 78 % sin nada más, y 66–70 % con dinámica desconocida.
- **Vehículos fuera de rango:** del 91 % al 83 % con las dos cosas.
- **Cómo choca cuando choca** (17 choques en escenarios posibles, con las dos cosas): 9 por salirse por arriba de la cabecera, 5 por el lateral y 3 contra una fila.
- **Tiempo por decisión:** entre 495 y 520 ms en estos ordenadores, justo en el límite de los 500 ms disponibles.

**6. Reentrenar con las correcciones no cambia el resultado.** Examen antiguo, sin perturbaciones, 10 repeticiones:

| Modelo | Completadas (media ± dispersión) |
|---|---|
| Oráculo E_pert (original) | 57,1 ± 12,0 % |
| Oráculo reentrenado con las correcciones | 57,4 ± 14,7 % |
| Alumno F_pert (original) | 58,1 ± 11,7 % |
| Alumno reentrenado | 60,1 ± 14,2 % |
| Oráculo entrenado además con ruido de sensores | 59,1 ± 8,3 % |
| Su alumno | 60,6 ± 9,1 % |

- **Ninguna diferencia es significativa** (p entre 0,73 y 0,96). Elegir "la mejor" política con 200 escenarios fijos es más correcto, pero las políticas no salen mejores: lo que se temía en la revisión (que ganara la política con más suerte) no tenía efecto medible.
- **El entrenamiento sigue fallando a veces:** 1 de las 10 repeticiones reentrenadas no aprendió la maniobra (22 %).
- **Entrenar con ruido de sensores no perjudica, pero tampoco hace falta.** En el examen nuevo con ruido, su alumno completa el 59,6 %, frente al 58,1 % del reentrenado sin ruido (p = 0,78). Lo único que cambia es que las repeticiones salen más parecidas entre sí (dispersión de 7 puntos en vez de 14), y con 10 repeticiones no se puede afirmar que sea por el ruido.
- **Los alumnos reentrenados, en el examen nuevo** (10 repeticiones, perturbaciones medias): F_pert 57,8 %, reentrenado 57,8 %, reentrenado con ruido 58,8 %. Sin diferencias.

**7. Cautelas.**
- Las magnitudes del ruido y de la dinámica desconocida son provisionales: no hay medidas del Twizy.
- El mejor modelo se examinó con una sola configuración, así que las comparaciones son escenario a escenario (McNemar), no entre repeticiones.

**El destilado del planificador** está en la entrada siguiente.

### 17 de noviembre: resultados del destilado del planificador (primeras 4 rondas)

> **En breve:** una sola red, sin imaginar nada, aprende buena parte de lo que hace el planificador. En escenarios de entrenamiento completa el **80–82 %** (F_pert, 70 %; el planificador, 93 %) y decide en **9 ms**. En el examen nuevo, la mejor de las dos redes completa el **73,0 %** y choca en el **3,2 %** de los escenarios; F_pert completa el 57,8 % y choca en un tercio. **Merece la pena, pero no sustituye al planificador:** hereda su prudencia, no su capacidad de salir de un atasco.

**1. Cómo fue aprendiendo** (la red sola, en los 400 escenarios de calibración de la biblioteca de entrenamiento, perturbaciones medias):

| Ronda | Red de 256 neuronas por capa | Red de 64 (como las de la reserva) |
|---|---|---|
| 0: copia al planificador mientras este conduce | 74,2 % | 61,3 % |
| 1: conduce la red, el planificador corrige | 74,8 % | 71,2 % |
| 2 | **80,5 %** | 80,5 % |
| 3 | 78,5 % | **82,2 %** |

<sub>Referencias en ese mismo conjunto: F_pert 70,2 %, planificador 92,8 %. Choques de las redes: 2–5 %.</sub>

- **Dejar conducir a la red y corregirla funciona:** la de 64 pasa del 61 % al 82 % en tres rondas.
- **La red pequeña llega tan lejos como la grande,** y todavía subía en la última ronda.

**2. Criterio fijado de antemano** (en ese conjunto):
- **Merece la pena** (superar a F_pert por 10 puntos): **sí**, por 10 y 12 puntos.
- **Sustituye al planificador** (quedar a menos de 5 puntos de él): **no**, queda a 11–12 puntos.

**3. En el examen nuevo** (541 escenarios posibles; cada red en su mejor ronda):

| Condición | Planificador | **Red de 64** | Red de 256 | F_pert (10 repeticiones) |
|---|---|---|---|---|
| Sin perturbaciones | 97,6 % | **77,3 %** | 65,8 % | 58,6 % |
| Perturbaciones medias | 93,7 % | **73,0 %** | 64,7 % | 57,8 % |
| Perturbaciones máximas | 89,5 % | **66,4 %** | 56,7 % | 53,5 % |
| Medias + ruido de sensores | 92,2 % | 76,7 % | 66,7 % | 58,7 % |
| Medias + dinámica desconocida | 90,2 % | 69,3 % | 62,8 % | 54,5 % |
| Medias + las dos cosas | 89,1 % | 73,2 % | 62,7 % | 55,5 % |

<sub>Choques sobre los 600 escenarios: red de 64, 2–4 %; red de 256, 4,5–7 %; F_pert, un tercio; planificador, 0–4 %.</sub>

- **La red pequeña es la mejor fuera del entrenamiento:** 73,0 % frente al 64,7 % de la grande, aunque en los escenarios de entrenamiento iban igualadas. Saca 15 puntos a F_pert y se queda a 21 del planificador.
- **Lo que hereda del planificador es la prudencia.** Choca en el 2–4 % de los escenarios; F_pert, en un tercio.
- **Lo que no hereda es salir de un atasco.** Casi todos sus fallos son quedarse sin tiempo (en la red de 256, 170 de 191), no choques. El planificador recuerda qué estaba haciendo (por ejemplo, "retroceder 2 s y después seguir con tal política"); la red no tiene memoria y, cuando se para, no arranca.
- **Fuera de lo practicado baja.** La red de 64 completa el 81 % en escenarios como los de entrenamiento y el 82 % con viñedos nuevos, pero el 66 % con vehículos nuevos y el 44 % en los casos límite. La de 256 baja antes: 62 % ya con viñedos nuevos. Solo se ha destilado con escenarios de entrenamiento.
- **Aguanta el ruido y la dinámica desconocida:** con las dos cosas, la red de 64 completa lo mismo que sin ellas (73,2 %).

**4. El coste, que era la razón de hacerlo.** La red con el filtro tarda unos **9 ms por paso**; el planificador, unos 500 ms por decisión con 70 políticas cargadas. Las maniobras que completa duran lo mismo (25 s y 2,8 tramos).

**5. Cautelas.**
- Hay una sola destilación de cada tamaño, sin repeticiones. Los 15 puntos que la red de 64 saca a F_pert superan la dispersión entre repeticiones de F_pert (±11), pero con una sola destilación no se puede dar una cifra firme, ni asegurar que la red pequeña sea siempre mejor que la grande. **La diferencia más clara es la de choques.**
- El examen de la red de 64 se cortó por un fallo del superordenador y hubo que relanzarlo.

**6. Cuatro rondas más no mejoran: el límite no son los datos.**

| | Escenarios de entrenamiento: rondas 4 a 7 | Examen nuevo, perturbaciones medias: 4 rondas → 8 |
|---|---|---|
| Red de 64 | 82,5 / 81,5 / 80,5 / 82,2 % | 73,0 % → 73,8 % (p = 0,71) |
| Red de 256 | 79,8 / 79,8 / 81,0 / 81,0 % | 64,7 % → 67,3 % (p = 0,17) |

- Las dos redes se quedan en torno al 81–82 % en entrenamiento desde la ronda 2 o 3. Con el doble de maniobras, el examen no cambia de forma significativa.
- La red de 64 con 8 rondas choca algo más (5,8 % frente a 3,2 %) y se queda sin tiempo algo menos: cambia paradas por choques, sin ganar maniobras.
- **Conclusión:** a esta red no le faltan ejemplos. Le falta lo que el planificador tiene y ella no: memoria de lo que estaba haciendo y práctica fuera de los rangos de entrenamiento.

**7. Qué sugiere.**
- **Darle memoria** (el historial reciente), para que pueda seguir una maniobra de varios segundos.
- **Destilar también con escenarios fuera de rango,** que es donde más pierde.
- **Usarlas juntas:** que conduzca la red y el planificador solo intervenga cuando la red se pare. Como la red casi nunca choca, se ahorraría casi todo el cálculo sin perder las maniobras que solo el planificador resuelve. No está probado.

### 17 de noviembre: tres tandas de experimentos, en marcha

> **En breve:** están lanzadas en el superordenador tres tandas que atacan lo que dejó a la vista el examen de robustez: cuánto aguanta antes de romperse, lo caro que es decidir, los choques con dinámica desconocida, las maniobras largas y lo que el simulador daba por fijo. Las reglas para dar cada cosa por buena se fijaron antes de lanzar. **Los resultados se añadirán aquí.** Un primer dato: el vehículo ya puede aprender por sí solo, mientras conduce, efectos que nadie le había descrito.

**Tanda 1: medir, sin tocar el modelo.**

| Experimento | Qué responde |
|---|---|
| **Curva de rotura** | ¿Hasta dónde aguanta? Dinámica desconocida ×1,5 y ×2; ruido de sensores ×2, ×3 y ×4. |
| **Las cinco rondas en el examen nuevo** | ¿La progresión de 10 políticas a 70, al filtro y a retroceder se repite en escenarios nuevos? |
| **Reserva a la mitad** | ¿Cuánto depende el resultado de qué políticas hay en la reserva? Cinco reservas de 35 políticas elegidas al azar entre las 70. |
| **Destilado repetido** | Dos destilaciones más de cada tamaño, para saber cuánto varían, y la red de 64 añadida a la reserva. |
| **Sin paredes laterales** | El mismo examen con las paredes a 6 m en lugar de a 2 m. |
| **Otros tamaños** | Vehículo más estrecho (1,0 m), más ancho (1,4 m) y más largo (voladizos de 0,5 m). |
| **Otras velocidades** | Vehículo a la mitad y a 1,5 veces su velocidad. Por semejanza, ir a la mitad de velocidad equivale a un vehículo el doble de grande, en un viñedo el doble de grande, que va a la velocidad de siempre. |

En los tres últimos no se reentrena nada: se cambia el examen y se vuelve a decidir qué escenarios son posibles.

**Tanda 2: abaratar y afinar el planificador** (protocolo en el README del experimento 10, "sexta ronda").

| Variante | Qué hace | Qué debe conseguir |
|---|---|---|
| **Perezoso** | Si lo que está haciendo sigue acabando bien con todos los vehículos imaginados, no imagina ninguna otra opción. | Mismo éxito con menos de la mitad de tiempo por decisión. |
| **De guardia** | Conduce la red destilada; el planificador solo interviene cuando la maniobra imaginada de la red no acaba bien. | Mismo éxito con menos de 100 ms de media. |
| **Prudente** | Puntúa cada opción con su peor vehículo imaginado, no con la media. | La mitad de choques con dinámica desconocida. |
| **Tramos** | Prefiere las maniobras de 5 tramos o menos y, a igualdad, la de menos cambios de marcha. | Más maniobras de 5 tramos o menos, sin perder en total. |
| **Apertura** | Al empezar prueba también abrirse hacia el lado contrario, que es como empieza un giro en bombilla. | Lo mismo. |

Primero se eligen en escenarios de entrenamiento; solo las elegidas pasan al examen.

**Tanda 3: las dos de más trabajo.**

- **Aprender mientras conduce lo que el modelo no explica** (sin etiquetas). El filtro solo identifica los efectos que conoce. Ahora, además, el vehículo compara en cada paso lo que predijo su mejor modelo con lo que ocurrió, y ajusta una corrección sencilla: si avanza más o menos de lo que marcan las ruedas, si se desliza de lado, si deriva en una dirección fija o si gira con el volante recto. Parte de cero y no se ha ajustado a nada.

  Comprobación en campo abierto, con efectos que el filtro no conoce (error al predecir dónde estará el vehículo 6 s después, tras 20 s conduciendo):

  | El vehículo real… | Sin la corrección | Con la corrección |
  |---|---|---|
  | se comporta como el modelo | 0,01 m | 0,01 m |
  | avanza un 12 % más de lo que marcan las ruedas | 0,39 m | 0,01 m |
  | tiene las ruedas descentradas 1,5° | 0,09 m y 3,1° | 0,01 m y 0,2° |
  | deriva 4 cm/s cuesta abajo | 0,16 m | 0,01 m |
  | todo a la vez, con volante lento, tope desigual y terreno irregular | 0,55 m | 0,13 m |

  Con ruido en los sensores funciona casi igual (0,38 m → 0,04 m en el segundo caso). **Falta lo importante:** ver en el examen si predecir mejor se traduce en menos choques. Criterio: recuperar al menos la mitad de los 3,5 puntos que se pierden con dinámica desconocida y bajar los choques del 1 %.
- **Red destilada con memoria.** La red sin memoria se queda en el 81–82 % y falla por quedarse parada. Esta ve además sus últimos 3,2 s y aprende también en qué estaba el planificador (siguiendo una política, parado o recuperándose). Criterio: 3 puntos más que la red sin memoria.
- **Prórroga cuando el entrenamiento se atasca.** Si al terminar el currículo no ha llegado al final, se entrena la mitad de pasos más. Se prueba con la repetición que no aprendió (se quedó en el 87,5 % del currículo).

**Estado.** La cuota de procesadores del grupo en el superordenador está casi llena hoy: corren 4 trabajos a la vez y el resto espera turno.

### 17 de noviembre: resultados de las tres tandas (primera parte)

> **En breve:** el planificador puede decidir en **un tercio del tiempo sin perder ni un escenario**; puede preferir maniobras más cortas (**+2 puntos** con 5 tramos o menos); y, aprendiendo mientras conduce lo que su modelo no explica, **recupera 3,3 de los 4,6 puntos** que perdía con ruido y dinámica desconocida y reduce esos choques a la mitad. La reserva no necesita 70 políticas: con 20–35 da lo mismo. Sin reentrenar, el planificador aguanta otros tamaños de vehículo mucho mejor que una política sola. **Lo que no ha salido:** puntuar con el peor caso, dejar conducir a la red destilada, la prórroga del entrenamiento atascado y el giro en bombilla.

**1. Planificador perezoso: mismo resultado en un tercio del tiempo.** Si lo que está haciendo sigue acabando bien con todos los vehículos imaginados, no imagina nada más. Así resuelve entre el 66 % y el 78 % de las decisiones.

| Examen nuevo | Completadas: antes → perezoso | Tiempo por decisión |
|---|---|---|
| Sin perturbaciones | 97,6 % → 97,6 % | 456 → **171 ms** |
| Medias | 93,7 % → 93,7 % | 520 → **199 ms** |
| Máximas | 89,5 % → 89,5 % | 492 → **223 ms** |
| Medias + ruido y dinámica desconocida | 89,1 % → 89,5 % | 495 → **220 ms** |

- **Cumple el criterio** (mismo éxito con menos de la mitad de tiempo). En tres de las cuatro condiciones acierta y falla exactamente en los mismos escenarios.
- Resuelve el problema del tiempo: antes cada decisión rozaba los 500 ms disponibles.

**2. Maniobras más cortas.** El planificador prefiere ahora las maniobras de 5 tramos o menos y, a igualdad, la de menos cambios de marcha; al empezar prueba además abrirse hacia el lado contrario.

| Examen nuevo | Completadas | …con 5 tramos o menos | Tramos por maniobra |
|---|---|---|---|
| Sin perturbaciones | 97,6 % → 97,2 % | 92,1 % → **94,1 %** | 2,69 → 2,34 |
| Medias | 93,7 % → 93,5 % | 87,4 % → **89,5 %** | 2,77 → 2,46 |
| Máximas | 89,5 % → 89,6 % | 82,8 % → **85,4 %** | 2,80 → 2,52 |

- **Sube 2–2,6 puntos el éxito con 5 tramos o menos.** El total no cambia de forma significativa (como mucho 0,4 puntos menos, p ≥ 0,5). Cada maniobra dura medio segundo menos.
- Elige la apertura hacia el lado contrario en el 17 % de los escenarios.

**3. Aprender mientras conduce lo que el modelo no explica.**

| Examen nuevo, perturbaciones medias | Antes | Con la corrección aprendida | Escenarios: pierde / gana |
|---|---|---|---|
| Sin nada más | 93,7 % | 93,3 % | 6 / 4 (p = 0,75) |
| + ruido de sensores | 92,2 % | 93,0 % | 5 / 9 (p = 0,42) |
| + dinámica desconocida | 90,2 % | 91,5 % | 9 / 16 (p = 0,23) |
| + las dos cosas | 89,1 % | **92,4 %** | 6 / 24 (**p = 0,001**) |

<sub>Choques con las dos cosas: del 3,8 % al 2,0 %. Sin perturbaciones y con las máximas: 97,2 % y 88,7 % (antes 97,6 % y 89,5 %, diferencias no significativas).</sub>

- **En la condición más dura recupera 3,3 de los 4,6 puntos perdidos** y reduce los choques a la mitad. Es el primer mecanismo sin etiquetas del trabajo que se traduce en más maniobras completadas.
- **Cumple el criterio solo en parte.** Recupera más de la mitad con las dos cosas, pero solo un tercio con dinámica desconocida sola (no significativo), y los choques no bajan del 1 %.
- **Tiene un coste pequeño cuando no hace falta:** 0,4–0,8 puntos menos sin dinámica desconocida, dentro del azar.
- Su calibración en escenarios de entrenamiento llegó después: completa el 90,9 %, igual que sin la corrección.

**4. Hasta dónde aguanta** (perturbaciones medias). No hay un punto de ruptura: se degrada de forma gradual.

| Dinámica desconocida | ×0,5 | ×1 | ×1,5 | ×2 |
|---|---|---|---|---|
| Completadas | 93,7 % | 90,2 % | 86,3 % | 82,6 % |
| Choques | 0,8 % | 2,0 % | 5,5 % | 8,0 % |

| Ruido de sensores | ×1 | ×2 | ×3 | ×4 |
|---|---|---|---|---|
| Completadas | 92,2 % | 92,6 % | 89,8 % | 87,8 % |
| Choques | 1,0 % | 2,3 % | 4,8 % | 5,2 % |

- Con el ruido ×2, decirle al filtro el nivel correcto vale 2 puntos (92,6 % frente a 90,6 %).
- A una política sola (F_pert) el ruido no le afecta, y la dinámica desconocida ×2 le cuesta 8 puntos, lo mismo que al planificador en proporción.

**5. Las cinco rondas se repiten en el examen nuevo** (sin perturbaciones / medias / máximas):

| Ronda | Examen nuevo | Examen antiguo |
|---|---|---|
| Imaginar con 10 políticas | 80,6 / 78,0 / 71,2 % | 80 / 77 / 72 % |
| 70 políticas | 85,6 / 83,7 / 77,4 % | 85 / 80 / 75 % |
| + imaginar varios vehículos | 85,4 / 82,6 / 77,8 % | 84 / 81 / 77 % |
| + identificar el vehículo con el filtro | 89,5 / 85,6 / 81,7 % | 89 / 85 / 80,5 % |
| + retroceder y reintentar | 97,6 / 93,7 / 89,5 % | 95 / 92 / 87,5 % |

**6. La reserva no necesita 70 políticas** (examen nuevo, perturbaciones medias, método completo):

| Políticas en la reserva | 5 | 10 | 20 | 35 | 70 |
|---|---|---|---|---|---|
| Completadas | 88,2 % | 92,1 % | 93,0 % | 93,7 ± 0,4 % | 93,7 % |
| Tiempo por decisión | 259 ms | 303 ms | 332 ms | 350 ms | 520 ms |

- **Con 35 elegidas al azar da lo mismo que con 70**, en cinco sorteos distintos (93,0–94,1 %): el resultado no depende de qué políticas haya. Responde a la cautela de que todas las repeticiones compartían la misma reserva.
- Con 10 ya pierde algo (p = 0,05) y con 5 pierde 5,5 puntos.
- **Añadir la red destilada a la reserva no ayuda** (93,7 % → 92,6 %, p = 0,26).

**7. Lo que el simulador daba por fijo, cambiado sin reentrenar** (perturbaciones medias; se comparan los mismos escenarios antes y después):

| Cambio | Planificador | F_pert | Red destilada |
|---|---|---|---|
| Vehículo más estrecho (1,0 m) | 93,9 % → **96,7 %** | 68,8 % → 76,4 % | 74,0 % → 75,9 % |
| Vehículo más ancho (1,4 m) | 96,3 % → **92,0 %** | 72,4 % → 62,3 % | 77,8 % → 74,1 % |
| Vehículo 40 cm más largo | 95,4 % → **93,5 %** | 71,2 % → 63,3 % | 76,3 % → 74,8 % |
| Vehículo 1,5 veces más rápido (**no vale**, corregido el 17 dic: la orden de velocidad no pasa de 0,83 m/s, así que no fue más rápido) | 93,7 % → 93,9 % | 68,6 % → 69,5 % | 73,8 % → 74,7 % |
| Paredes laterales a 6 m | 93,7 % → 94,3 % | 68,7 % → 69,1 % | 73,9 % → 74,1 % |

- **El planificador aguanta otros tamaños mucho mejor que una política sola:** con el vehículo más ancho pierde 4 puntos y F_pert pierde 10 (y choca en el 40 %); con el más largo, 2 frente a 8. El planificador imagina con las medidas reales; las políticas nunca vieron otro tamaño.
- **Sin paredes laterales no cambia nada en lo que ya sabía hacer… ni aprovecha el sitio nuevo.** Con las paredes a 6 m pasan a ser posibles 55 escenarios que antes no lo eran; el planificador solo completa el 15 % de ellos, y las políticas solas, ninguno. Las políticas se entrenaron con paredes a 2 m y no saben maniobrar más abierto.
- **El giro en bombilla sigue sin aparecer.** Sin paredes solo 5 escenarios más admiten una maniobra de un solo tramo, y en los 5 el modelo usa 3, también con la apertura hacia el lado contrario. Las paredes no eran lo que lo impedía: las políticas no saben hacerlo.

**8. Lo que no ha funcionado.**
- **Puntuar con el peor vehículo imaginado** ("prudente"): en escenarios de entrenamiento pierde 7 puntos (90,9 % → 83,6 %) porque se queda parado demasiado. Descartado por la regla, sin examen.
- **Dejar conducir a la red destilada con el planificador de guardia:** en entrenamiento parecía mejor (+0,9), pero en el examen pierde 1,1–1,5 puntos y tarda 160–200 ms, no los menos de 100 que pedía el criterio. No se adopta. El planificador perezoso consigue el mismo ahorro sin perder nada.
- **La prórroga del entrenamiento atascado:** con 5 millones de pasos más, la repetición que no aprendió pasa del 87,5 % al 90 % del currículo y sigue completando el 22 %. Alargar no basta; habría que reiniciar con otra semilla.
- **Repetir el destilado:** la segunda red de 64 completa el 63,4 % en el examen (la primera, el 73,0 %). La ventaja de la red pequeña sobre la grande no era fiable (detalle en la entrada siguiente).

**El resto** (vehículo lento, red con memoria, destilaciones repetidas y la versión que lo junta todo) está en la entrada siguiente.

### 17 de noviembre: resultados de las tres tandas (segunda parte)

> **En breve:** juntando lo que funcionó (perezoso, maniobras cortas y corrección aprendida) sale un planificador que completa lo mismo que el mejor modelo, con **3 puntos más de maniobras de 5 tramos o menos, la mitad de choques y la mitad de tiempo por decisión**. No cumple del todo el criterio fijado: el tiempo queda en el 52 %, no por debajo del 50 %. Con un vehículo a la mitad de velocidad el planificador solo necesita **imaginar el doble de lejos**. La red destilada con memoria mejora en entrenamiento, pero choca más. Repetido tres veces por tamaño, el destilado da un 65 ± 5 % en el examen.

**1. Séptima ronda: todo lo que funcionó, junto** (examen nuevo; quinta ronda → séptima):

| Condición | Completadas | …con 5 tramos o menos | Choques | Tiempo por decisión |
|---|---|---|---|---|
| Sin perturbaciones | 97,6 % → 96,7 % | 92,1 % → 93,7 % | 0 % → 0 % | 456 → 212 ms |
| Medias | 93,7 % → 93,5 % | 87,4 % → 90,4 % | 0 % → 0,2 % | 520 → 256 ms |
| Máximas | 89,5 % → 89,5 % | 82,8 % → 86,0 % | 0 % → 0 % | 492 → 279 ms |
| Medias + ruido de sensores | 92,2 % → 93,0 % | 84,8 % → 89,6 % | 1,0 % → 0,3 % | 510 → 276 ms |
| Medias + dinámica desconocida | 90,2 % → 91,1 % | 83,7 % → 86,3 % | 2,0 % → 2,0 % | 511 → 255 ms |
| Medias + las dos cosas | 89,1 % → 91,1 % | 82,8 % → 87,1 % | 3,8 % → 1,5 % | 495 → 278 ms |
| **Media de las seis** | 92,0 % → **92,5 %** | 85,6 % → **88,9 %** | 1,1 % → **0,7 %** | 497 → **260 ms** |

- **Criterio fijado de antemano** para adoptarla como mejor modelo:
  - no perder más de 1 punto en ninguna condición: **sí** (la peor, 0,9 puntos sin perturbaciones);
  - ganar con ruido y dinámica desconocida: **sí en la dirección** (+2,0 puntos), pero no es significativo (p = 0,09);
  - tardar menos de la mitad: **no, por poco** (el 52 % de media; entre el 47 % y el 57 % según la condición).
- **En la práctica:** completa lo mismo, con maniobras más cortas (2,4–2,6 tramos en vez de 2,7–2,9, y casi 1 s menos), menos choques y la mitad de cálculo. Juntas las seis condiciones, pierde 45 escenarios y gana 59 (p = 0,20).
- **Con 35 políticas no vale:** pierde 1,7 puntos sin perturbaciones (p = 0,004).
- **La corrección aprendida no estropea nada donde no hace falta:** en los 400 escenarios de entrenamiento completa el 90,9 %, igual que sin ella.
- **Si solo se quiere abaratar,** el planificador perezoso solo sí cumple su criterio: mismos escenarios resueltos con el 38–45 % del tiempo.
- **Decisión (17 de noviembre): la séptima ronda pasa a ser el mejor modelo,** sabiendo que el punto del tiempo no se cumple del todo. La quinta ronda queda como referencia para comparar con todo lo anterior.

**2. Un vehículo a la mitad de velocidad** (con el doble de tiempo). Por semejanza, equivale a un vehículo el doble de grande, en un viñedo el doble de grande, que va a la velocidad de siempre.

| Modelo | Velocidad normal → mitad | Choques |
|---|---|---|
| Planificador, imaginando 30 s (como hasta ahora) | 93,7 % → 84,7 % | 0 % |
| Planificador, imaginando 60 s | 93,7 % → **95,6 %** | 0 % |
| F_pert | 68,6 % → 36,6 % | 58 % |
| Red destilada | 73,8 % → 60,4 % | 10 % |

- **El fallo era una constante fija, no el método.** El planificador imaginaba 30 s y las maniobras del vehículo lento duran unos 50. Imaginando 60 s gana 16 escenarios y pierde 6.
- **Lo que hay que escalar con el vehículo es cuánto tiempo se imagina.** Es una de las constantes "a medida" que señalaba la revisión.
- **Una política sola no aguanta otra velocidad:** pierde 32 puntos. Nunca se entrenó con otra velocidad máxima.
- Con esto se completa el cuadro de la primera parte: el planificador aguanta otro ancho, otro largo y otra velocidad porque imagina con las medidas reales; las políticas solas, no.

**3. Red destilada con memoria.** Ve sus últimos 3,2 s y aprende también en qué estaba el planificador.

| | Sin memoria (media de 3 destilaciones) | **Con memoria** (1 destilación) |
|---|---|---|
| Red de 64, escenarios de entrenamiento | 82,9 % | **87,0 %** |
| Red de 256, escenarios de entrenamiento | 78,7 % | 82,2 % |
| Red de 64, examen nuevo (perturbaciones medias) | 68,5 % | 71,5 % |
| Red de 256, examen nuevo | 61,6 % | 67,3 % |
| Choques en el examen | 5 % | 10–16 % |

- **Criterio "la memoria ayuda"** (3 puntos más en entrenamiento): **sí** con las dos (+4,1 y +3,5 puntos sobre la media de las redes sin memoria).
- **Sustituye al planificador** (quedar a menos de 5 puntos del 92,8 %): **no**, se queda a 5,8.
- **En el examen gana 3–6 puntos, dentro de lo que varía una destilación de otra (±5), y choca el doble o el triple.** La memoria cambia paradas por intentos: se queda sin tiempo menos veces (25 % frente a 31–37 %), pero algunos de esos intentos acaban en choque. Pierde así la mejor cualidad de la red destilada.

**4. Cuánto varía el destilado.** Tres destilaciones de cada tamaño (sin memoria):

| Red | Escenarios de entrenamiento | Examen nuevo (medias): las tres | Media | Choques |
|---|---|---|---|---|
| De 64 | 82,9 ± 0,8 % | 73,0 / 63,4 / 68,9 % | **68,5 ± 4,8 %** | 5,2 % |
| De 256 | 78,7 ± 1,6 % | 64,7 / 56,7 / 63,4 % | **61,6 ± 4,3 %** | 5,3 % |

- **El 73 % de la primera red de 64 fue el mejor sorteo de los seis.** Lo típico de una red destilada es un 65 ± 5 % en el examen.
- **La red pequeña tiende a ser mejor** (68,5 % frente a 61,6 %), pero con tres destilaciones de cada una la diferencia no es concluyente (p ≈ 0,14).
- **Frente a F_pert** (57,8 ± 10,7 %): la red destilada completa unos 7 puntos más de media y choca seis veces menos (5 % frente a un tercio).
- En entrenamiento todas quedan muy parecidas; las diferencias aparecen fuera de lo practicado.

**5. Resumen de las tres tandas.**

| Propuesta | Resultado |
|---|---|
| Planificador perezoso | **Funciona:** mismo resultado en un tercio del tiempo. |
| Preferir maniobras cortas y apertura | **Funciona:** +2 a +3 puntos con 5 tramos o menos. |
| Corrección aprendida mientras conduce | **Funciona en parte:** +3,3 puntos y la mitad de choques en la condición más dura. |
| Séptima ronda (las tres juntas) | **Casi:** igual éxito, mejor en todo lo demás; el tiempo queda en el 52 %. |
| Curva de rotura | Degradación gradual, sin punto de ruptura. |
| Las cinco rondas en el examen nuevo | Se repiten. |
| Reserva más pequeña | Con 20–35 políticas da lo mismo que con 70 en la quinta ronda. |
| Otros tamaños y velocidades, sin reentrenar | El planificador aguanta; las políticas solas, no. |
| Puntuar con el peor caso | No funciona: pierde 7 puntos. |
| Red destilada al volante, planificador de guardia | No funciona: pierde 1–1,5 puntos. |
| Red destilada con memoria | Mejora en entrenamiento, pero choca más en el examen. |
| Añadir la red destilada a la reserva | No ayuda. |
| Prórroga del entrenamiento atascado | No funciona. |
| Giro en bombilla | No aparece, ni sin paredes ni con la apertura. |
| Sin paredes laterales | No estropea nada, pero no aprovecha el sitio nuevo (15 % de lo recién posible). |

### 17 de noviembre: fin de calle oblicuo (parcelas que no son rectangulares)

> **En breve:** hasta ahora todas las filas acababan a la misma altura. En una parcela triangular o trapezoidal acaban escalonadas. Se ha añadido al simulador y se ha medido el modelo actual **sin reentrenar nada**. **Hasta ±10° el mejor modelo aguanta** (91–93 %, frente al 93,5 %). **A ±20° pierde entre 9 y 13 puntos, y a ±30° entre 22 y 33.** No choca: cuando no sabe, se para. Una política sola y la red destilada se hunden ya con 10°. Para parcelas con más de unos 10° hay que **entrenar políticas con el ángulo variado**.

**Por qué se mide.** Todo el entrenamiento supone que el fin de calle es perpendicular a las filas. En una parcela triangular no lo es. Es una duda planteada al repasar los resultados.

<p align="center">
  <img src="media/oblique_row_end.png" alt="El mismo viñedo con el fin de calle a menos 20 grados, perpendicular y a más 20 grados" width="720">
</p>
<p align="center"><sub>El mismo viñedo con tres fines de calle. Verde: filas. Sombreado: cabecera. Línea gris: camino de referencia del planificador clásico.</sub></p>

**Qué se ha añadido al simulador.**

- Un dato nuevo: el **ángulo del fin de calle**. Las filas acaban escalonadas sobre una recta inclinada ese ángulo.
- La cabecera es la franja paralela a esa recta, con la misma anchura de siempre medida en perpendicular.
- La entrada de la calle de destino queda sobre la recta: **más adelante** que la salida con ángulo positivo, **más atrás** con ángulo negativo.
- Con ángulo cero, el simulador es exactamente el de siempre (16 pruebas nuevas; 88 en total).

**Quién conoce el ángulo.**

- **Sí:** el simulador interno del planificador y la solución clásica. Lo leen del mapa.
- **No:** las políticas. Reciben los 3 números del viñedo de siempre y nunca han visto un destino que no esté a la altura de la salida.

**Qué se mide.** Los 600 escenarios del examen nuevo con el fin de calle a ±10°, ±20° y ±30°, con perturbaciones medias. El planificador clásico vuelve a decidir cuáles son posibles (entre 541 y 565, según el ángulo). El protocolo se fijó antes de medir y no tiene criterio de aprobado: sirve para decidir si hay que reentrenar.

**Resultados** (maniobras posibles completadas; entre paréntesis, escenarios con choque):

| Fin de calle | Mejor modelo (séptima ronda) | Quinta ronda | F_pert (una política) | Red destilada | Solución clásica |
|---|---|---|---|---|---|
| −30° | 57,9 % (0 %) | 57,3 % (0 %) | 12,9 % (65 %) | 11,9 % (12 %) | 47,8 % (41 %) |
| −20° | 82,9 % (0 %) | 82,9 % (0 %) | 22,9 % (61 %) | 20,4 % (15 %) | 50,9 % (41 %) |
| −10° | **91,2 %** (0 %) | 90,6 % (0 %) | 46,8 % (48 %) | 40,3 % (15 %) | 49,4 % (43 %) |
| 0° (lo de siempre) | 93,5 % (0,2 %) | 93,7 % (0 %) | 68,6 % (33 %) | 73,8 % (6 %) | 43,4 % (47 %) |
| +10° | **92,8 %** (0 %) | 92,6 % (0 %) | 25,9 % (69 %) | 45,8 % (20 %) | 41,8 % (50 %) |
| +20° | 80,5 % (0 %) | 80,7 % (0 %) | 9,4 % (80 %) | 19,9 % (45 %) | 40,3 % (48 %) |
| +30° | 71,7 % (0,2 %) | 71,2 % (0 %) | 1,3 % (86 %) | 8,1 % (59 %) | 35,9 % (50 %) |

- **El mejor modelo aguanta ±10°.** En los escenarios posibles en los dos exámenes pierde 1–2 puntos: de 94,0 % a 92,0 % con −10° (p = 0,05) y de 94,4 % a 93,4 % con +10° (p = 0,36).
- **A partir de 20° pierde de verdad:** 9–13 puntos con ±20° y 22–33 con ±30° (comparando escenario a escenario).
- **No choca:** 1 choque en los 3.568 episodios de los seis ángulos. Lo que no resuelve lo deja parado o a medias.
- **Una política sola se hunde ya con 10°:** F_pert pasa del 68,6 % al 46,8 % y al 25,9 %, y choca en la mitad o más de los escenarios. Con +30° completa el 1,3 % y choca en el 86 %. No sabe que las filas y el borde de la cabecera están en otro sitio.
- **El ángulo positivo es peor para una política sola:** el destino queda más adelante y la maniobra que ha aprendido acaba contra la fila que ahora sobresale.
- **La red destilada también se hunde** (40–46 % con ±10°, 8–20 % más allá). Con ángulo negativo choca en el 12–15 %, menos que F_pert; con +20° y +30°, en el 45–59 %.
- **La solución clásica apenas nota el ángulo** (36–51 %, frente al 43,4 %), porque planifica con el mapa real. Solo con +30° pierde algo (6 puntos, p = 0,002). Sigue chocando en el 40–50 %.
- **Séptima y quinta ronda dan lo mismo** en los seis ángulos.
- F_pert es la repetición 0 y la red destilada es la mejor de las seis, como en el resto del examen nuevo. Las caídas se miden contra el mismo modelo, así que valen igual.

**El mejor modelo, con más detalle:**

| Fin de calle | Escenarios que pierde / gana | Con 5 tramos o menos | Tiempo por decisión | La política principal acabaría sola (según el simulador interno) |
|---|---|---|---|---|
| −30° | 179 / 4 | 54,7 % | 432 ms | 12 % |
| −20° | 53 / 7 | 78,5 % | 323 ms | 24 % |
| −10° | 19 / 8 | 88,0 % | 281 ms | 49 % |
| 0° | — | 90,4 % | 256 ms | 61 % |
| +10° | 12 / 7 | 90,6 % | 304 ms | 20 % |
| +20° | 75 / 7 | 78,0 % | 373 ms | 4 % |
| +30° | 121 / 7 | 68,3 % | 407 ms | 0 % |

- **El planificador compensa mucho.** Con +30°, la política principal no acabaría sola ninguna maniobra, y aun así el planificador completa el 71,7 % encadenando trozos de unas políticas y otras (9 cambios de política por maniobra, frente a 4).
- **Le cuesta más cálculo:** el modo perezoso acepta menos veces lo que ya estaba haciendo, y el tiempo por decisión sube de 256 a unos 420 ms.
- **Los dos signos fallan de forma distinta.**
  - *Destino más atrás (ángulo negativo):* se queda parado. En los fallos pasa parado entre el 42 % y el 71 % del tiempo. Lo peor es saltar 5 o 6 calles con −30°: completa el 16 % (137 escenarios). Ahí el destino queda entre 6 y 13 m por detrás de la salida.
  - *Destino más adelante (ángulo positivo):* lo intenta muchas veces y no acaba. En los fallos hace unos 6 tramos y se queda a unos 2 m del destino, mal orientado.
- **Las cabeceras estrechas sufren más:** en el tercio más estrecho completa el 39 % con −30° y el 51 % con +30°.
- **Con ±30°, la solución clásica resuelve parte de lo que el mejor modelo no resuelve:** 86 de 238 fallos con −30° y 44 de 157 con +30°. Entre los dos llegarían al 73,1 % y al 79,6 %. Con ±10° y ±20° apenas se complementan (menos de 2,5 puntos).

**Interpretación** (no comprobada escenario a escenario). Las políticas trazan la maniobra de la parcela rectangular. El simulador interno, que sí conoce el ángulo, ve que esa maniobra acabaría contra una fila o fuera de la cabecera, y el planificador la descarta. Por eso no choca. Pero en la reserva no hay ninguna política que sepa hacer la maniobra oblicua, así que solo le queda improvisar con trozos. Hasta 10° le basta; a partir de 20°, no.

**Qué se concluye.**

- **Hasta unos 10°, el modelo actual vale tal cual.**
- **Para ángulos mayores hay que entrenar políticas con el ángulo variado.** No hace falta darles el ángulo como un número más: lo deducen de dónde está el destino. El planificador, el filtro y el simulador interno no necesitan cambios: ya trabajan con el ángulo.
- **Se repite lo visto con otros vehículos:** lo que imagina con el mapa real aguanta; lo que solo ha practicado un caso, no.
- **Opción barata para ángulos negativos grandes:** añadir la solución clásica a la reserva del planificador, como un candidato más.

**Límites de esta medida.**

- Es una sola forma de parcela oblicua: fin de calle recto y cabecera paralela a él. No cubre cabeceras que se estrechan (en cuña) ni fines de calle curvos.
- Las paredes laterales artificiales del simulador siguen estando, a 2 m.
- El ángulo se da por conocido (sale del mapa). No se ha medido qué pasa si el mapa lo da con error.

### 17 de noviembre: entrenar con el fin de calle oblicuo (experimento 13)

> **En breve:** se entrenan políticas que practican la maniobra con el fin de calle inclinado entre −35° y +35°, y se añaden a la reserva del planificador. La pregunta: ¿recupera lo que pierde con ±20° y ±30°?

**Qué se hace.**

- **Escenarios de entrenamiento nuevos:** 3.000 viñedos y vehículos variados, como siempre, pero cada uno con su propio ángulo del fin de calle, sorteado entre −35° y +35°. El planificador clásico calcula para cada uno el camino guía.
- **La política no recibe el ángulo como dato.** Le basta con saber dónde está el destino, que ya recibía: antes estaba siempre a la altura de la salida, y ahora puede estar más adelante o más atrás. Gracias a eso:
  - se puede partir de las políticas ya entrenadas, en lugar de empezar de cero;
  - las nuevas entran en la reserva del planificador sin cambiar nada más.
- **Tres entrenamientos:**
  - **E_pert_obl:** el oráculo de siempre, afinado con los escenarios oblicuos (10 repeticiones). Es el principal.
  - **E_pert_obl0:** lo mismo, pero desde cero (5 repeticiones), para saber si partir de lo aprendido ayuda.
  - **F_pert_obl:** su alumno, que deduce el vehículo del historial (10 repeticiones).

**Criterio fijado antes de entrenar.** El mejor modelo con las 10 políticas nuevas en su reserva pasa a ser el mejor modelo si, frente al actual:

- gana **al menos 5 puntos de media con ±20° y ±30°**;
- **no pierde más de 1 punto** con 0° ni con ±10°;
- y sigue sin chocar (menos del 1 % de los escenarios).

Los exámenes son los mismos de la medida anterior. Ninguno comparte escenarios con los de entrenamiento. Protocolo completo en `experiments/13_oblicuo/README.md`.

### 17 de noviembre: resultados del experimento 13 (fin de calle oblicuo)

> **En breve:** añadir a la reserva del planificador 10 políticas que han practicado el fin de calle oblicuo **recupera gran parte de lo perdido**. Con ±20° y ±30°, **11 puntos más de media**: de 57,9 % a 79,6 % con −30° y de 71,7 % a 82,2 % con +30°. Con 0° y ±10° da lo mismo que antes y sigue sin chocar. **Cumple el criterio fijado.** Las políticas solas aprenden algo, pero se quedan en el 20–50 % y chocan en la mitad de los escenarios: sin el planificador, el entrenamiento no basta.

**1. El planificador con las políticas nuevas** (la séptima ronda con las 10 de E_pert_obl en la reserva, 80 en total). Maniobras posibles completadas, en los mismos escenarios:

| Fin de calle | Séptima ronda | **Con las políticas nuevas** | Diferencia (puntos) | Pierde / gana | Con 5 tramos o menos | Tiempo por decisión |
|---|---|---|---|---|---|---|
| −30° | 57,9 % | **79,6 %** | **+21,8** | 2 / 125 | 54,7 → 75,8 % | 432 → 371 ms |
| −20° | 82,9 % | **85,0 %** | +2,2 | 6 / 18 | 78,5 → 81,4 % | 323 → 300 ms |
| −10° | 91,2 % | 91,0 % | −0,2 | 4 / 3 | 88,0 → 87,8 % | 281 → 289 ms |
| 0° | 93,5 % | 93,5 % | 0,0 | 2 / 2 | 90,4 → 90,2 % | 256 → 244 ms |
| +10° | 92,8 % | 92,6 % | −0,2 | 6 / 5 | 90,6 → 90,4 % | 304 → 298 ms |
| +20° | 80,5 % | **90,3 %** | **+9,7** | 4 / 58 | 78,0 → 87,4 % | 373 → 311 ms |
| +30° | 71,7 % | **82,2 %** | **+10,5** | 18 / 76 | 68,3 → 79,3 % | 407 → 301 ms |

- **Criterio fijado antes de entrenar:**
  - ganar al menos 5 puntos de media con ±20° y ±30°: **sí, +11,0** (p < 0,001 en tres de los cuatro; con −20°, p = 0,02);
  - no perder más de 1 punto con 0° ni con ±10°: **sí** (0,0, −0,2 y −0,2);
  - menos del 1 % de choques: **sí** (1 choque en 4.168 episodios, en el mismo escenario con 0° que ya chocaba antes).
- **Decide más rápido donde antes le costaba:** con ±20° y ±30° el tiempo por decisión baja de 323–432 ms a 300–371 ms. Ahora la reserva tiene políticas que hacen bien la maniobra oblicua, y el modo perezoso acepta más veces la que lleva.
- **Con −20° apenas gana** (+2,2 puntos): ahí el mejor modelo ya completaba el 83 %.

**2. Las políticas solas** (media de las repeticiones; entre paréntesis, escenarios con choque):

| Fin de calle | E_pert (10) | E_pert afinado con el ángulo (10) | E_pert desde cero con el ángulo (5) |
|---|---|---|---|
| −30° | 9,8 % (61 %) | 28,2 % (61 %) | **44,9 %** (53 %) |
| −20° | 19,6 % (60 %) | 38,4 % (55 %) | **53,2 %** (46 %) |
| −10° | 42,5 % (49 %) | 47,6 % (49 %) | **57,7 %** (43 %) |
| 0° | 57,6 % (39 %) | 51,4 % (46 %) | 57,0 % (41 %) |
| +10° | 27,8 % (60 %) | 47,6 % (47 %) | 47,5 % (46 %) |
| +20° | 10,5 % (71 %) | 33,6 % (51 %) | 36,8 % (47 %) |
| +30° | 2,9 % (79 %) | 19,8 % (62 %) | 26,6 % (57 %) |

- **Aprenden la maniobra oblicua, pero no del todo:** con ±30° pasan del 3–10 % al 20–45 %. Siguen chocando en la mitad de los escenarios, como cualquier política sola.
- **Desde cero sale mejor que afinando,** sobre todo con ángulo negativo (+10 a +17 puntos), y sin perder con 0°. El afinado pierde 6 puntos con 0°: al aprender lo nuevo olvida algo de lo de siempre. Con 5 y 10 repeticiones y mucha dispersión (de ±4 a ±24 puntos), es una tendencia, no una conclusión firme.
- **El planificador no necesita políticas perfectas:** con políticas que solas completan el 20–35 % con ±30°, él completa el 80–82 %.

**Qué se concluye.**

- **Para parcelas oblicuas basta con añadir a la reserva políticas que las hayan practicado.** El planificador, el filtro y el simulador interno no cambian, y lo que ya funcionaba sigue igual.
- **El ángulo no hace falta como dato:** las políticas lo deducen de dónde está el destino.
- **Queda margen:** con ±30° completa el 80–82 %, frente al 93,5 % con 0°. Las políticas entrenadas desde cero son mejores que las afinadas; añadirlas también a la reserva podría ayudar (sin probar).

**3. Los alumnos (secundario).** Los alumnos de las políticas oblicuas (F_pert_obl, que deducen el vehículo del historial) rinden como sus profesores: 19–48 % con los ángulos oblicuos (los profesores, 20–48 %), frente al 3–43 % de F_pert. Con 0°, 51,2 % frente a 57,8 %: pierden lo mismo que el afinado. Si el planificador usa como política propia un alumno oblicuo en lugar de F_pert, da casi lo mismo que la octava ronda: gana 3,4 puntos con −20° (p < 0,001) y empata en el resto. No se adopta: el protocolo fijaba de antemano cuál era el modelo principal, y elegir otro tras ver el examen sería ajustarlo al examen.

**Decisión (17 de noviembre): la séptima ronda con las 10 políticas oblicuas en la reserva pasa a ser el mejor modelo (octava ronda).** La séptima queda como referencia.

**Comprobación con el fin de calle perpendicular** (examen nuevo de 600 escenarios; séptima → octava):

| Condición | Completadas | Pierde / gana | Choques | …con 5 tramos o menos | Tiempo por decisión |
|---|---|---|---|---|---|
| Sin perturbaciones | 96,7 % → 96,9 % | 1 / 2 | 0 % → 0 % | 93,7 % → 93,5 % | 212 → 211 ms |
| Medias | 93,5 % → 93,5 % | 2 / 2 | 0,2 % → 0,2 % | 90,4 % → 90,2 % | 256 → 244 ms |
| Máximas | 89,5 % → 89,6 % | 1 / 2 | 0 % → 0 % | 86,0 % → 86,0 % | 279 → 293 ms |
| Medias + ruido de sensores | 93,0 % → 92,4 % | 6 / 3 | 0,3 % → 1,0 % | 89,6 % → 88,7 % | 276 → 274 ms |
| Medias + dinámica desconocida | 91,1 % → 91,5 % | 3 / 5 | 2,0 % → 1,5 % | 86,3 % → 86,3 % | 255 → 300 ms |
| Medias + las dos cosas | 91,1 % → 91,3 % | 3 / 4 | 1,5 % → 1,2 % | 87,1 % → 87,1 % | 278 → 290 ms |

- **Con el fin de calle perpendicular da lo mismo que la séptima** en las seis condiciones: ninguna diferencia es significativa (p ≥ 0,5).
- Con ruido de sensores choca en 6 escenarios en lugar de 2 (1,0 % frente a 0,3 %). Es poco para sacar conclusiones, pero conviene vigilarlo.
- El tiempo por decisión es parecido: entre 211 y 300 ms.

### 25 de noviembre: revisión del proyecto y de lo publicado, y vías para la fase siguiente

> **En breve:** se ha repasado todo el trabajo y lo publicado hasta hoy para decidir cómo seguir hacia un modelo más robusto y más general, basado en un **modelo del mundo aprendido** (una red que predice qué pasará con cada orden) o, al menos, que aprenda sin etiquetas. **No se ha entrenado nada.** Tres conclusiones: el mejor modelo funciona gracias a un simulador interno escrito a mano, no a lo aprendido sin etiquetas; varias pruebas negativas no eran pruebas justas de la idea; y hoy faltan tres cosas para poder decir que se supera lo publicado. Se proponen unos cimientos y seis vías.

**Cómo.** Se leyeron este informe, los README de los 13 experimentos y el código del entrenamiento, del modelo del mundo, del planificador y del destilado. Tres búsquedas bibliográficas en paralelo cubrieron modelos del mundo, robustez y adaptación, y cabeceras y maniobras tipo coche (detalle y referencias en [estado_del_arte.md](estado_del_arte.md), sección 6). Lo único que se ejecutó fue una medida de velocidad del simulador por lotes.

**1. Qué dicen de verdad los resultados.**

- **El salto del 58 % al 94–97 % viene de tres piezas:** simular antes de actuar, identificar el vehículo con el filtro y poder elegir entre muchas políticas distintas.
- **El simulador interno está escrito a mano** (el modelo de bicicleta). Lo aprendido sin etiquetas aporta poco al mejor modelo:
  - JEPA, nada;
  - el modelo del mundo del experimento 04, una alarma de parada que el mejor modelo no usa;
  - el alumno que deducía el vehículo fue sustituido por el filtro.
- **La excepción es la corrección aprendida mientras conduce** (+3,3 puntos en la condición más dura). Es la única pieza sin etiquetas que suma maniobras, y de ella sale la vía 1.

**2. Lo que no se probó en condiciones justas** (leído en el código; nada se ha repetido).

| Qué | Cómo se hizo | Por qué no es concluyente |
|---|---|---|
| **Entrenar una política** | 8 simuladores a la vez, 10 millones de pasos, sin normalizar ni lo que la red recibe ni la recompensa, y con posiciones absolutas | ±11 puntos entre repeticiones, 1 de cada 10 que no aprende y una red grande que sale peor son los síntomas conocidos de entrenar así [CHAIN, Bjorck22]. El "techo del 58 %" puede venir del entrenamiento y no del método. Todo lo demás (80 políticas, destilado) se apoya en ese techo |
| **Modelo del mundo con MPPI** (exp. 04) | Miraba 2 s, sin estimar "cuánto falta desde aquí", sin política que propusiera órdenes, con datos solo de E_pert y F_pert y 21 minutos de entrenamiento | Los métodos publicados planifican aún más corto (3–5 pasos) y dejan el largo plazo a un valor aprendido [TDMPC2, BMPC]. Sin él, el 0 % era lo esperable |
| **JEPA** | Como ayuda de un alumno que ya igualaba al oráculo | No había nada que ganar. Además, con 12 números limpios de entrada, lo publicado tampoco encuentra ventaja en predecir un resumen abstracto [Ni24] |
| **Destilado** (exp. 12) | Una red sin memoria copia la orden del planificador | El planificador elige entre maniobras distintas y recuerda lo que estaba haciendo. Copiar la media de dos maniobras válidas da "quedarse parado". Lo publicado usa trozos de varias órdenes, una cabeza que elige o difusión [ACT, AMPC-dif] |
| **Dinámica "que nadie conoce"** | 6 efectos escritos por nosotros | La corrección aprendida tiene justo las piezas que describen 3 de ellos (avanzar de más, deriva y ruedas descentradas). En parte mide ajustar un modelo bien planteado, no resistir a lo desconocido |
| **Solución clásica** | Hybrid A* + seguidor: 43–66 % | Lo publicado con Hybrid A* + optimización da 15 y 16 de 16 [Wei25]. Además, la clásica no recibe ni el filtro ni el simulador interno: no se sabe si las políticas hacen falta o bastaría un MPPI clásico en ese mismo simulador |
| **Ruido de sensores** | Independiente en cada paso | El error de un GPS real dura segundos (deriva y saltos) y llega con retraso |

**Un dato a favor del primer punto.** El simulador por lotes del experimento 10 da entre 20.000 y 75.000 pasos por segundo en un solo núcleo del portátil (lotes de 1.000 a 4.000 vehículos, órdenes al azar). El entrenamiento actual da unos 3.850 con 9 núcleos. Es una medida orientativa, pero dice que entrenar con cien veces más datos está al alcance sin tarjeta gráfica.

**3. Dónde queda el trabajo frente a lo publicado.**

- **Parece nuevo** (no se ha encontrado nada igual):
  - cambio de calle aprendido con marcha atrás y retardo de cambio de marcha;
  - elegir entre decenas de políticas simulándolas en un modelo cuyos parámetros se identifican en marcha;
  - un examen de 600 escenarios (lo habitual son 16 a 51).
- **No es nuevo:** RL en cabeceras [Pindl24]; RL que duplica a Hybrid A* en aparcamiento [HOPE, ParkBench]; políticas como propuestas de un planificador por muestreo [BiasedMPPI]; filtro de partículas + MPPI [PRMPPI]; el principio de simular políticas y quedarse con la mejor [Bertsekas, MPDM].
- **Lo que falta para decir "supera lo publicado":**
  1. una solución clásica fuerte y con la misma información;
  2. una prueba fuera de nuestro simulador: otro simulador más fiel, o un benchmark ajeno (los de aparcamiento de HOPE y ParkBench);
  3. en las revistas de robótica agrícola, vehículo real: todos los trabajos clásicos comparables lo incluyen. Aplazado desde el 5 de noviembre.

**4. Cimientos y seis vías.** Ninguna empezada.

| Vía | Qué es | Qué se espera | Coste y riesgo |
|---|---|---|---|
| **0. Cimientos** | Entrenar con miles de simuladores a la vez y normalizando; una solución clásica fuerte (Hybrid A* + optimización + seguimiento que conozca el retardo, y un MPPI clásico en el simulador interno con el filtro); un examen ajeno | Saber si una política sola pasa del 58 % y si las políticas hacen falta. Condiciona todas las demás | Bajo. Días |
| **1. Modelo del mundo híbrido** | El modelo de bicicleta más una red pequeña que aprende, sin etiquetas, lo que la bicicleta no explica. Se adapta con el historial reciente y dice cuánto se fía de sí misma | Recuperar lo que se pierde con dinámica desconocida (hoy 89–92 % y 1–4 % de choques) y dejar los choques por debajo del 1 %. Es la pieza que serviría con datos reales | Medio-bajo. Cabe en procesador |
| **2. Modelo del mundo por tramos** | Una red que predice cómo acaba "seguir la política *i* hasta el próximo cambio de marcha": dónde queda el vehículo, si choca y cuánto tarda. Con ella se planifican 2–4 tramos en vez de 300 pasos | Decidir en milisegundos en vez de 200–300 ms, encontrar combinaciones de políticas que hoy no se prueban y destilar bien el planificador (elegir política es una sola respuesta; la orden, no) | Medio. Es la más novedosa: no se ha encontrado nada igual |
| **3. Modelo del mundo latente con valor** | El experimento 04 bien hecho, al estilo TD-MPC2 / BMPC: modelo, valor aprendido y política que propone, entrenados juntos | Una referencia de "todo aprendido" con la que comparar | Medio-alto. Pide tarjeta gráfica (horas por entrenamiento) |
| **4. JEPA con percepción y dos escalas** | Que el modelo reciba los obstáculos cercanos (rejilla o LiDAR simulado) y aprenda su resumen prediciendo; un nivel lento que propone subobjetivos y uno rápido que conduce | Que la misma red valga para cualquier mapa. Es donde JEPA tiene sentido: entrada grande y horizonte largo | Alto. Lo publicado aún planifica solo a corto plazo |
| **5. Tarea general: llegar a una postura** | Entrenar "alcanzar cualquier postura entre obstáculos" con el objetivo visto desde el vehículo, en parcelas y aparcamientos generados al azar, sin camino guía | Un solo modelo para cabeceras, parcelas irregulares y aparcamiento, medible en benchmarks ajenos | Medio-alto. Hay que rehacer lo que recibe la política y reentrenar la reserva |
| **6. Reserva diseñada** | En vez de 80 repeticiones al azar, unas 20 políticas entrenadas para ser distintas (bombilla, marcha atrás, en Y) y otras entrenadas justo donde fallan todas | Giro en bombilla, casos límite y parcelas oblicuas, con una reserva cuatro veces menor | Bajo-medio. Cabe en procesador |

**5. Orden propuesto.**

1. **Cimientos (vía 0).** Si una política sola sube al 75–80 %, todo lo demás se abarata; si un MPPI clásico iguala al planificador, cambia lo que aporta el trabajo.
2. **Vías 1 y 2 como núcleo:** un modelo del mundo aprendido a dos escalas. La 1 predice el movimiento paso a paso y aprende sin etiquetas; la 2 predice tramos enteros y permite planificar lejos. Las dos caben en el superordenador sin tarjeta gráfica.
3. **Vía 6 en paralelo,** porque es barata y da al planificador políticas que hoy no tiene.
4. **Vía 5 como capítulo de generalización,** con los benchmarks de aparcamiento.
5. **Vías 3 y 4,** solo si hay tarjeta gráfica y tiempo: la 3 como referencia y la 4 como la apuesta de más riesgo.

**Cautelas.**

- Las fuentes las leyeron tres búsquedas automáticas; las marcadas con † en [estado_del_arte.md](estado_del_arte.md) solo se comprobaron en un fragmento.
- Lo del punto 2 son hipótesis razonadas a partir del código y de lo publicado, no resultados.

### 25 de noviembre (tarde): cimientos, puesta en marcha (experimento 14)

> **En breve:** se eligió empezar por los cimientos (vía 0). Están escritas y probadas sus tres partes, con los criterios fijados antes de entrenar o examinar nada. La referencia: una política sola completa el **56,7 ± 14,2 %** en el examen nuevo, entre el 20 % y el 71 % según la repetición. **Resultados hasta ahora:** (C) con errores de GPS que duran, el mejor modelo vuelve a chocar y no cumple el criterio; (A) las variantes originales fallan porque escalar las entradas por sus límites impide aprender, y la receta que salió de la búsqueda de ajustes no sube el techo con los datos de siempre (60,5 ± 5,7 %), pero **con 4 veces más datos sí: 70,3 ± 4,4 %** (+13,6 puntos, p = 0,015); (B) las políticas aprendidas sí hacen falta: sin ellas el planificador completa el 62,5 % en lugar del 93,5 %, aunque sigue sin chocar.

**Parte A: ¿el techo de una política sola es del método o del entrenamiento?**

- **Dos sospechas concretas, leídas en el código:**
  - *Entradas sin normalizar.* La política recibe posiciones en metros (de −10 a 20) junto a números entre 0 y 1. Con entradas tan grandes, las neuronas de la primera capa se saturan y aprenden despacio.
  - *Recompensa sin normalizar.* Completar la maniobra vale +100 y chocar hasta −60. Al principio el crítico (la red que estima cuánta recompensa queda) se equivoca muchísimo, y el límite que se pone al tamaño de cada corrección se aplica a política y crítico **juntos**: mientras el crítico falla, la política casi no avanza.
- **Cuatro variantes** del oráculo E_pert_val, 10 repeticiones cada una:

  | Variante | Qué cambia | Coste |
  |---|---|---|
  | `E_pert_norm` | Entradas llevadas a [−1, 1] y recompensa normalizada | ×1 |
  | `E_pert_norm_ln` | Lo anterior + normalización por capas | ×1 |
  | `E_pert_lote` | `E_pert_norm` con 4 veces más datos: 32 simuladores a la vez y 40 millones de pasos | ×4 |
  | `E_pert_lote_ancha` | `E_pert_lote` + normalización por capas + red 4 veces más ancha, con la mitad de paso de aprendizaje | ×4 |

- **Criterio fijado antes de entrenar** (examen nuevo de 600 escenarios, perturbaciones medias):
  - *sube el techo* si gana al menos 5 puntos a la referencia (p < 0,05);
  - *es más fiable* si la dispersión entre repeticiones baja a la mitad y ninguna queda por debajo del 40 %;
  - se adopta la variante más barata que suba el techo. Si ninguna lo hace, el techo no viene de aquí y se informa como resultado negativo.
- **La referencia, medida hoy** (E_pert_val en el examen nuevo, 10 repeticiones):

  | Perturbaciones | Completadas | De la peor a la mejor repetición | Choques |
  |---|---|---|---|
  | Ninguna | 56,9 ± 14,3 % | 21–73 % | 42 % |
  | Medias | 56,7 ± 14,2 % | 20–71 % | 42 % |
  | Máximas | 53,3 ± 13,8 % | 17–67 % | 44 % |

  Con tanta dispersión, "subir el techo" exige en la práctica unos 10 puntos, salvo que la variante sea también más regular.
- **Con las opciones apagadas, el entrenamiento es exactamente el de siempre.**

**Parte B: imaginar sin políticas aprendidas.**

- **La pregunta:** ¿cuánto del 94–97 % se debe a las 80 políticas aprendidas y cuánto a imaginar con el vehículo identificado?
- **Qué se ha construido:** el planificador del mejor modelo, pero eligiendo entre candidatas clásicas en lugar de redes. Las candidatas son el seguidor de la solución clásica sobre cuatro caminos de Hybrid A*: tres con más o menos holgura a las filas y uno solo hacia delante. Lo demás es igual: el filtro, imaginar con varios vehículos posibles, parar y la corrección aprendida mientras conduce. Cuando lo mejor es parar, vuelve a planificar desde donde está (hasta 6 veces).
- **Criterio fijado antes de examinar** (frente a la octava ronda, con perturbaciones medias y en la condición más dura):
  - a 3 puntos o menos: las políticas aprendidas no hacen falta para el resultado;
  - a 10 puntos o más: la reserva aprendida está justificada;
  - entre medias: aportan, pero menos de lo que parecía.
- **Comprobado:** el seguidor, al separarlo en una función que comparten la clásica y el planificador nuevo, da la misma orden paso a paso.

**Parte C: errores de GPS que duran.**

- **Qué se añade al examen** (nivel provisional, sin medidas del Twizy): un error de posición de 3 cm que dura unos 20 s, un salto de unos 10 cm durante 3 s una vez por minuto, y la posición y el rumbo con 0,1 s de retraso. Ni el filtro ni el simulador interno lo saben.
- **Criterio fijado antes de examinar:** el resultado se sostiene si el mejor modelo pierde menos de 5 puntos y choca en menos del 2 % de los escenarios.
- **Apagado, el simulador es exactamente el de siempre.**
- Quedan fuera por ahora los benchmarks públicos de aparcamiento (necesitan que la política vea el objetivo y los obstáculos desde el vehículo: van con la vía 5) y los registros reales.

**Pruebas automáticas:** pasan las 102 (88 de antes y 14 nuevas).

**Dos incidencias.**
- El portátil se quedó sin memoria al lanzar dos entrenamientos de prueba junto a los exámenes (0,9 GB libres). Se pararon: esas variantes se entrenan en el superordenador.
- La primera redacción del protocolo de la parte B pedía 9 caminos por replanificación. Se dejaron en 4 antes de examinar nada, porque cada camino de Hybrid A* tarda decenas de segundos.

**Primera señal de la parte A, antes de cualquier examen: normalizar sin más rompe el entrenamiento.**

- **Qué se vio** en los registros, con los entrenamientos a medias: las dos variantes baratas (`E_pert_norm` y `E_pert_norm_ln`) **se atascan en las 20 repeticiones**. A los 5–6 millones de pasos siguen entre el 22 % y el 28 % de la maniobra; la referencia la aprende entera hacia los 3 millones.
- **Por qué:** la política deja de explorar. Repetición 0 de cada una:

  | | Cuánto cambia la política en cada actualización | Cuánto varía las órdenes para explorar |
  |---|---|---|
  | Referencia | poco (0,014 → 0,10) | 0,33 → 0,21 |
  | Entradas y recompensa normalizadas | cada vez más (0,017 → más de 1) | 0,22 → **0,01** |
  | Lo anterior + normalización por capas | muchísimo (0,08 → más de 3) | 0,10 → **0,00** |
  | Normalizadas + 4 veces más datos | poco y estable (0,012 → 0,015) | 0,22 → 0,17 |

- **Qué significa.** Confirma la sospecha, pero al revés de lo esperado. Sin normalizar, el error enorme del crítico frenaba de rebote a la política, y los ajustes de siempre **solo funcionaban gracias a ese freno accidental**. Al quitarlo, la política da pasos demasiado grandes y se queda sin explorar. Con 4 veces más datos por actualización no pasa.
- **Enmienda al protocolo, escrita antes de examinar nada:** se añaden tres variantes iguales pero con el paso de aprendizaje adaptado para que cada actualización cambie la política lo justo (la regla habitual en robots con patas, con su valor por defecto y sin ajustar a nada nuestro): `E_pert_norm_kl`, `E_pert_norm_ln_kl` y `E_pert_lote_ancha_kl`. El examen, la referencia y el criterio no cambian. Las cuatro originales se dejan terminar y se examinan igual.
- **Por qué no es ajustar al examen:** la decisión sale de cómo va el entrenamiento, cuando ninguna variante se había examinado.

**Segunda señal, una hora después: la enmienda es estable pero lenta.**

- Con el paso adaptado, la política ya no deja de explorar, pero aprende despacio: a los 7 de 10 millones de pasos va por el 30 % de la maniobra.
- La variante con 4 veces más datos va sana y también despacio: en su repetición 0 completa el 37 % de la validación a los 32 millones de pasos.
- Lo más probable es que ninguna cumpla el criterio. Pero eso no respondería a la pregunta, porque los ajustes del entrenamiento se hicieron para el modo sin normalizar.

**Búsqueda de ajustes, eligiendo con la validación y nunca con el examen** (decidida el 25 de noviembre por la tarde).

- **La vara de medir.** Cada entrenamiento se valida cada 320.000 pasos en 200 escenarios de la biblioteca de entrenamiento que no practica, siempre los mismos. La referencia llega ahí al **72–75,5 % en 9 de sus 10 repeticiones** (la décima no aprendió). Es un dato nuevo: en el examen esas mismas repeticiones van del 20 % al 71 %. **Lo que cambia de una repetición a otra es cuánto generaliza, no cuánto aprende.**
- **Tres sospechas que la búsqueda separa:**
  - *escalar las entradas* deja la tolerancia de llegada (0,30 m) en 0,02 unidades, y la red necesita mucha más precisión que con metros;
  - *la exploración* se colapsa si nada la sostiene;
  - *el paso* de la enmienda era demasiado prudente: la referencia se movía entre 2 y 10 veces más en cada actualización.
- **Siete configuraciones,** todas con la recompensa normalizada, 3 repeticiones cada una: con las entradas escaladas o sin escalar, con un suelo para la exploración o sin él, y con el paso fijo o adaptado a un cambio mayor.
- **Regla fijada antes de lanzar:** gana la de mejor validación media; solo pasa a la confirmación si queda como mucho 2 puntos por debajo de la referencia (71,8 % o más). La ganadora se entrena entonces con 10 repeticiones, y también con 4 veces más datos, y pasa el examen con el criterio de siempre.
- **Si ninguna pasa,** la parte A se cierra con resultado negativo: dentro de esta búsqueda, normalizar no iguala al entrenamiento de siempre.

**Resultado de examen de las dos variantes baratas originales: fallidas, como se preveía.** `E_pert_norm` completa el 0,0 % y `E_pert_norm_ln` el 0,4 % de las maniobras posibles (referencia, 56,7 %); ninguna de sus 20 repeticiones terminó el currículo. No suben el techo ni son más fiables.

**Primera pista de la búsqueda, todavía con los entrenamientos a medias** (registros de entrenamiento, no examen): **lo que rompe el aprendizaje es escalar las entradas, no normalizar la recompensa.**

- Las tres configuraciones con las entradas escaladas se atascan en el 25–28 % de la maniobra, igual que antes, aunque se sostenga la exploración y se limite el paso.
- Con las entradas en metros y la recompensa normalizada, el currículo avanza más deprisa que en la referencia: una repetición va por el 78 % de la maniobra a los 1,4 millones de pasos (la referencia la termina hacia los 3).
- Sin suelo de exploración, la dispersión de las órdenes vuelve a caer (0,04), aunque el currículo avance.
- Las cuatro variantes originales y las tres de la enmienda llevaban todas las entradas escaladas: por eso iban mal o despacio. La elección se hará con la regla fijada, cuando acaben las 21.

**Primer resultado de examen del experimento 14 (parte C): con errores de GPS que duran, el mejor modelo vuelve a chocar.**

Examen nuevo de 600 escenarios, perturbaciones medias. Cada condición se compara, escenario a escenario, con la misma sin errores de GPS:

| Modelo | Solo ruido de sensores | + errores de GPS | + errores de GPS ×2 | Ruido y dinámica desconocida | + errores de GPS |
|---|---|---|---|---|---|
| **Mejor modelo** (octava ronda) | 92,4 % (choca en el 1,0 %) | 90,8 % (2,8 %) | 82,8 % (7,8 %) | 91,3 % (1,2 %) | **86,3 % (5,2 %)** |
| F_pert (una política) | 69,9 % (33 %) | 64,9 % (37 %) | 59,7 % (42 %) | 66,9 % (35 %) | 62,5 % (39 %) |
| Clásica (vehículo medio) | 43,3 % (47 %) | 42,3 % (48 %) | 37,5 % (50 %) | 42,0 % (49 %) | 36,6 % (52 %) |

- **Criterio fijado de antemano** (perder menos de 5 puntos y chocar en menos del 2 %): **no se cumple.**
  - Solo con errores de GPS pierde 1,7 puntos (pierde 16 escenarios y gana 7, p = 0,09), pero choca en el 2,8 %.
  - Con dinámica desconocida además, pierde 5,0 puntos (34 frente a 7, p = 0,00003) y choca en el 5,2 %.
- **Cómo falla:** de los 17 choques con errores de GPS, 11 son contra una fila. El modelo cree estar unos centímetros más allá de donde está, y en las calles estrechas no sobra ninguno.
- **Con el doble de error** pierde casi 10 puntos y choca en el 7,8 %.
- **A todos les afecta parecido:** una política sola pierde 4–5 puntos; la clásica, entre 1 y 5.
- **Qué significa.** El "casi nunca choca" del mejor modelo depende de saber con exactitud dónde está. Es el punto más débil encontrado hasta ahora, y lo que más pesa para el vehículo real. El planificador no tiene en cuenta que su posición puede estar equivocada: no deja más margen cuando sabe menos. Es justo lo que debería aportar el modelo del mundo híbrido (vía 1), que dice cuánto se fía de sí mismo.
- **Cautela:** las magnitudes (3 cm que duran 20 s, saltos de 10 cm, 0,1 s de retraso) son provisionales, sin medidas del Twizy.

**Resultado de la búsqueda de ajustes (parte A, 25 de noviembre por la noche): hay una receta con la recompensa normalizada que iguala a la referencia en validación, y aprende antes.**

Éxito en los 200 escenarios de validación (los de la biblioteca de entrenamiento que no se practican), 3 repeticiones por configuración. **No es el examen.**

| Configuración | Validación (media) | Por repetición | Millones de pasos hasta superar el 50 % |
|---|---|---|---|
| Referencia (sin normalizar) | 73,8 % | 74,0 / 73,0 / 74,5 | 2,9 / 3,2 / 2,6 |
| 1–3: entradas escaladas (con suelo, con paso adaptado o con ambos) | 0,0 % | 0 en las 9 | nunca |
| 4: sin escalar, paso adaptado | 20,5 % | 3,5 / 3,0 / 55,0 | – / – / 8,6 |
| 5: sin escalar, suelo de exploración | 66,2 % | 60,0 / 69,5 / 69,0 | 8,3 / 2,2 / 1,6 |
| **6: sin escalar, suelo y paso adaptado** | **74,0 %** | 73,5 / 74,0 / 74,5 | **1,9 / 1,9 / 1,9** |
| 7: sin escalar, solo la recompensa normalizada | 17,0 % | 39,0 / 1,5 / 10,5 | nunca |

- **Gana la configuración 6** con la regla fijada, y pasa a la confirmación (hacía falta 71,8 %): recompensa normalizada, entradas en metros como siempre, un suelo para la exploración y el paso de aprendizaje adaptado.
- **No aprende más que la referencia, pero sí antes y más parejo:** las tres repeticiones superan el 50 % a los 1,9 millones de pasos; la referencia, entre 2,6 y 3,2.
- **Normalizar solo la recompensa rompe el entrenamiento** (17 %). Hacen falta las dos correcciones juntas: con una sola se queda en 66 % o en 20 %.
- **Con las entradas escaladas no aprende ninguna.** La causa, medida: los límites declarados de cada entrada son mucho más anchos que lo que la maniobra recorre. Dividir por ellos encoge las posiciones 15–20 veces y a la vez dobla los 7 números del vehículo y del viñedo. La red ve las posiciones 30–40 veces más pequeñas respecto al resto, en una tarea que pide 0,30 m de precisión.
- **Lo que se hizo mal:** escalar por los límites fue una mala elección de diseño de la variante. No dice nada contra normalizar las entradas con su media y su dispersión medidas, que queda sin probar.
- **Confirmación con el examen:** 10 repeticiones de la ganadora (`E_pert_gan`, resultado en el bloque siguiente) y otras 10 con 4 veces más datos (`E_pert_gan_lote`, resultado más abajo). La validación igual a la de la referencia no anticipa el examen: allí la referencia va del 20 % al 71 % con una validación casi idéntica.

**Confirmación de la receta ganadora con el examen (parte A): no sube el techo; evita los entrenamientos fallidos.**

10 repeticiones de la receta ganadora (`E_pert_gan`) en el examen de 600 escenarios, maniobras posibles completadas:

| Perturbaciones | Referencia | Receta ganadora | Diferencia |
|---|---|---|---|
| Ninguna | 56,9 ± 14,3 % (21–73 %) | 59,0 ± 7,3 % (46–71 %) | +2,1 |
| **Medias (criterio)** | 56,7 ± 14,2 % (20–71 %) | **60,5 ± 5,7 %** (51–70 %) | +3,8 |
| Máximas | 53,3 ± 13,8 % (17–67 %) | 56,7 ± 6,3 % (45–65 %) | +3,4 |

- **"Sube el techo": no.** Gana 3,8 puntos, que no se distinguen del azar (p = 0,45); hacían falta 5.
- **"Es más fiable": sí, según el criterio fijado.** La dispersión baja a menos de la mitad y la peor repetición completa el 51 %. Las 10 repeticiones aprenden la maniobra.
- **Cautela:** ese "sí" se debe a una sola repetición de la referencia, la que no aprendió (20 %). Quitándola, la referencia completa el 60,8 ± 6,3 %, igual que la receta nueva (−0,3 puntos, p = 0,92). Con 10 repeticiones, 0 fallidas frente a 1 no demuestra nada todavía.
- **Es la misma política, aprendida antes:** por familias de escenarios rinde igual que la referencia, y la lotería con los viñedos no vistos sigue ahí (del 43 % al 81 % según la repetición).
- **Qué aporta con los datos de siempre:** no deja repeticiones sin aprender y aprende en dos tercios de los pasos. **El techo de una política sola sigue en torno al 60 %** mientras no se le den más datos.
- **Qué significa para la pregunta de la parte A.** Normalizar la recompensa y controlar el paso no mueven el techo. Lo que separa una política buena de una mediocre es cómo generaliza a viñedos que no ha visto, y eso hoy depende del azar. Con 4 veces más datos sí se mueve: está más abajo, en el bloque del 26 de noviembre.

**Exámenes de las variantes originales y de la enmienda (parte A): ninguna de las siete sube el techo.**

| Variante | Completadas (10 repeticiones) | De la peor a la mejor | Choques | Terminan el currículo |
|---|---|---|---|---|
| Referencia | 56,7 ± 14,2 % | 20–71 % | 42 % | – |
| `E_pert_norm` | 0,0 % | 0–0 % | 94 % | 0 de 10 |
| `E_pert_norm_kl` | 0,1 % | 0–0 % | 95 % | 0 de 10 |
| `E_pert_norm_ln` | 0,4 % | 0–2 % | 83 % | 0 de 10 |
| `E_pert_norm_ln_kl` | 0,1 % | 0–1 % | 95 % | 0 de 10 |
| `E_pert_lote` (4 veces más datos) | 35,3 ± 10,0 % | 18–50 % | 63 % | 6 de 10 |
| `E_pert_lote_ancha` (además, red más ancha con normalización por capas) | 0,2 % | 0–1 % | 96 % | 0 de 10 |
| `E_pert_lote_ancha_kl` (la anterior con el paso adaptado) | 45,1 ± 2,6 % | 41–48 % | 48 % | 10 de 10 |

- Todas llevan las entradas escaladas, así que **miden el daño del escalado**, no si la normalización por capas o más datos ayudan.
- `E_pert_lote` lo compensa en parte con 4 veces más datos, pero queda 21 puntos por debajo (p = 0,001).
- **La red ancha sin el paso adaptado no aprende** (0,2 %), ni con 60 millones de pasos.
- **La red ancha con el paso adaptado aprende, pero generaliza peor.** Completa el 45,1 %, 11,6 puntos menos que la referencia (p = 0,03). Dentro de lo entrenado rinde igual que las demás (73 %); en viñedos no vistos se queda en el 26 % (la referencia, 55 %), y las 10 repeticiones coinciden (22–30 %). Cambia tres cosas a la vez (entradas escaladas, normalización por capas y red ancha), así que no se sabe cuál lo causa.
- **Un descuido en el criterio.** Esa variante cumple "es más fiable" al pie de la letra (dispersión pequeña y ninguna repetición por debajo del 40 %) rindiendo peor: la regla no exigía no empeorar. No se adopta; la receta ganadora también la cumple, cuesta 4 veces menos y no pierde.
- **"4 veces más datos" se prueba limpio en la confirmación** (`E_pert_gan_lote`): sube el techo al 70,3 %, más abajo.

**Parte B, comprobación local antes del examen** (40 escenarios con perturbaciones medias, 39 posibles; **no es el examen**):

| | Completadas (de 39) | Choques (de 40) | Sin tiempo |
|---|---|---|---|
| Planificador sin políticas | 29 | 0 | 11 |
| Mejor modelo (octava ronda) | 34 | 0 | 6 |
| Clásica (vehículo medio) | 19 | 13 | 8 |

- **Hereda el "no chocar":** imaginar con el vehículo identificado evita los 13 choques de la clásica, sin ninguna red.
- **Se queda por debajo del mejor modelo:** sus fallos son quedarse parado tras agotar las 6 replanificaciones, casi siempre en escenarios al límite.
- **Con 39 escenarios no se aplica el criterio.** Lo dice el examen de 600, en el bloque siguiente.
- **Es caro:** el planificador clásico de caminos gasta una mediana de 157 s por episodio en el portátil.

**Resultado del examen de la parte B: las políticas aprendidas sí hacen falta.**

Examen de 600 escenarios, los mismos para los tres. Maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Condición | Clásica (vehículo medio) | Planificador sin políticas | Mejor modelo (octava ronda) |
|---|---|---|---|
| Sin perturbaciones | 50,6 % (45 %) | 73,9 % (0,2 %) | 96,9 % (0 %) |
| Perturbaciones medias | 43,4 % (47 %) | **62,5 % (0 %)** | **93,5 %** (0,2 %) |
| Perturbaciones máximas | 35,1 % (49 %) | 50,3 % (0 %) | 89,6 % (0 %) |
| Ruido de sensores y dinámica desconocida | 42,0 % (49 %) | **52,1 %** (1,7 %) | **91,3 %** (1,2 %) |

- **Criterio fijado de antemano:** a 10 puntos o más del mejor modelo, la reserva de políticas aprendidas está justificada. Queda a **31 y a 39 puntos**. Se cumple con mucho margen.
- **Qué aporta cada pieza** (perturbaciones medias, reparto aproximado):
  - *Imaginar con el vehículo identificado y poder parar:* de 43 % a 62 %, y de chocar en el 47 % de los escenarios a no chocar en ninguno. Sin ninguna red.
  - *Las políticas aprendidas como candidatas:* de 62 % a 93,5 %.
- **Cómo falla sin políticas:** nunca choca; se queda parado. De sus 203 fallos, 160 son agotar las 6 replanificaciones.
- **Falla donde hay que maniobrar marcha atrás:**

  | Tramos de la maniobra | Escenarios | Sin políticas | Mejor modelo |
  |---|---|---|---|
  | 1 (solo hacia delante) | 303 | 82,8 % | 98,3 % |
  | 3 | 167 | 49,7 % | 92,8 % |
  | 4 o 5 | 62 | 1,6 % | 72,6 % |

- **Por qué:** al imaginar al seguidor clásico sobre un camino con varias maniobras, con los retardos reales del vehículo y el segundo que tarda en cambiar de marcha, casi ninguno llega sin rozar. El planificador prefiere entonces parar. Las políticas aprendidas sí saben maniobrar con esos retardos.
- **Además es lento:** 4,4 s por decisión de media, contando el planificador de caminos. El mejor modelo decide en 0,2–0,3 s y hay 0,5 s disponibles.
- **Qué significa.** Las dos piezas hacen falta y hacen cosas distintas: imaginar con el vehículo identificado da la **seguridad** (no chocar) y las políticas aprendidas dan la **destreza** (completar las maniobras difíciles). Para la fase siguiente, un modelo del mundo sin buenas candidatas no bastaría.
- **Alcance:** vale para esta reserva clásica (el seguidor de siempre sobre 4 caminos de Hybrid A*). Un seguidor que anticipe los retardos, o un MPPI clásico alrededor del camino, podría recortar parte de la diferencia. No se ha probado.

**De dónde sale la dispersión entre repeticiones de una política sola: de la geometría que no ha visto.**

Se ha desglosado el examen de la referencia (ya hecho) por familias de escenarios. Sin contar la repetición que no aprendió:

| Familia de escenarios | Completadas (media ± dispersión entre 9 repeticiones) | De la peor a la mejor |
|---|---|---|
| Viñedo y vehículo dentro de lo entrenado | 73,9 ± 2,7 % | 70–78 % |
| Vehículo fuera de lo entrenado | 64,3 ± 2,7 % | 60–69 % |
| Viñedo fuera de lo entrenado | 59,9 ± 13,7 % | **46–84 %** |
| Los dos fuera | 48,9 ± 13,4 % | **37–74 %** |
| Casos al límite de lo posible | 40,7 ± 6,3 % | 30–48 % |

- **Dentro de lo entrenado todas las repeticiones rinden igual,** y coincide con la validación (74 %).
- **La diferencia está en los viñedos que no ha visto:** dos repeticiones de nueve completan el 82–84 %; las otras siete, el 46–59 %. Con el mismo entrenamiento, que generalice o no depende del azar.
- **La validación no lo detecta** (correlación con el examen: 0,1). Avisa de si el entrenamiento ha funcionado, pero no sirve para elegir la política que mejor generaliza. Tampoco para buscar ajustes que generalicen mejor: por eso la receta ganadora iguala a la referencia en validación y hay que esperar al examen.
- **Qué se prepara:** un conjunto de desarrollo de 600 escenarios, generado igual que el examen pero con otro azar, para poder elegir sin tocar el examen. Ya está generado: 537 de sus 600 escenarios son posibles (541 en el examen) y ninguno coincide con los del examen. **Todavía no se usa para nada**; cómo usarlo se fijará antes de mirar un solo resultado con él.

**La receta ganadora con 4 veces más datos (parte A, 26 de noviembre de madrugada): sube el techo de una política sola del 57 % al 70 %.**

La misma receta, pero cada actualización de la red usa 4 veces más maniobras de práctica (32 simuladores a la vez en lugar de 8; 40 millones de pasos en lugar de 10). 10 repeticiones, examen de 600 escenarios, maniobras posibles completadas:

| Perturbaciones | Referencia | Receta ganadora | Receta ganadora con 4 veces más datos | Frente a la referencia |
|---|---|---|---|---|
| Ninguna | 56,9 ± 14,3 % | 59,0 ± 7,3 % | 69,1 ± 5,3 % | +12,2 |
| **Medias (criterio)** | 56,7 ± 14,2 % | 60,5 ± 5,7 % | **70,3 ± 4,4 %** (65–80 %) | **+13,6** |
| Máximas | 53,3 ± 13,8 % | 56,7 ± 6,3 % | 64,8 ± 4,2 % | +11,5 |

- **"Sube el techo": sí.** Gana 13,6 puntos (p = 0,015); hacían falta 5 con p < 0,05.
- **"Es más fiable": sí.** La peor de las 10 repeticiones completa el 65 % (la mejor de la referencia, el 71 %), y todas aprenden la maniobra.
- **No se debe a la repetición fallida de la referencia:** sin ella gana 9,5 puntos (p = 0,002). Frente a la misma receta con los datos de siempre gana 9,8 (p = 0,0005).
- **Cautela estadística:** contra la referencia se han comparado 9 variantes en este examen, y con tantas comparaciones un p de 0,015 solo no bastaría. Las otras dos comparaciones sí aguantan esa corrección.
- **Choca menos:** en el 27 % de los escenarios, frente al 42 % de la referencia.
- **Mejora en todo tipo de escenarios**, entre 11 y 17 puntos:

  | Familia de escenarios | Referencia | Con 4 veces más datos |
  |---|---|---|
  | Viñedo y vehículo dentro de lo entrenado | 68,6 % | **86,1 %** |
  | Vehículo fuera de lo entrenado | 59,5 % | 72,5 % |
  | Viñedo fuera de lo entrenado | 55,4 % | 68,8 % (55–82 % según la repetición) |
  | Los dos fuera | 44,8 % | 56,1 % |
  | Casos al límite de lo posible | 40,4 % | 54,2 % |

- **Las maniobras largas mejoran, pero siguen siendo lo difícil:** las de 5 tramos pasan del 11 % al 27 %.
- **La validación deja de estancarse en el 74 %:** llega al 85 %. El 74 % no era un límite de la tarea.
- **Dos pegas:**
  - *Mueve el volante más bruscamente:* 3,2 grados por paso, frente a 1,3 de la referencia.
  - *Cuesta unas 8 veces más cálculo:* 2 horas con 33 núcleos por entrenamiento, frente a 50 minutos con 9.
- **Lo que este resultado no separa:** con más simuladores cambian a la vez los datos por actualización y los datos totales. No se ha entrenado el control con 4 veces más pasos y los 8 simuladores de siempre.
- **Qué se adopta:** esta receta, con 4 veces más datos, pasa a ser la de entrenamiento.
- **Respuesta a la pregunta de la parte A.** Parte del techo de una política sola venía de cómo se entrenaba, como se sospechaba el 25 de noviembre. Hacen falta las dos cosas juntas: los ajustes solos dan 3,8 puntos, y más datos con las entradas mal escaladas dejaban la política en el 35 %.
- **En contexto:** el mejor modelo (el planificador) completa el 93,5 % y casi nunca choca. Una política sola, aun con la receta nueva, choca en uno de cada cuatro escenarios. La receta no sustituye al planificador; puede darle mejores candidatas.
- **Dos preguntas que abre, sin lanzar todavía:**
  - *¿Más datos todavía siguen subiendo?* Para probarlo con cien veces más hace falta un entorno de entrenamiento más rápido, sobre el simulador por lotes que ya usa el planificador.
  - *¿Políticas mejores hacen mejor al planificador?* Las nuevas se pueden añadir a su reserva sin tocar el código. No está probado.

**En el superordenador no queda nada en marcha.** Las nueve variantes de la parte A tienen ya su examen.

### 26 de noviembre: políticas nuevas en la reserva del planificador (experimento 15)

> **En breve:** se comprueba si las políticas entrenadas con la receta nueva, que solas completan el 70 % en lugar del 57 %, hacen mejor al planificador al añadirlas a su reserva. La composición de la reserva se elige con un conjunto de escenarios distinto del examen, y el examen se usa una sola vez, para confirmar. **Resultado: las políticas nuevas ayudan al planificador, pero poco (entre 1 y 2 puntos, sobre todo en maniobras largas), y ninguna de las reservas probadas cumple los criterios fijados. El mejor modelo sigue siendo la octava ronda.** En el primer examen la reserva de 21 políticas completó más (96,3 % frente a 93,5 %) pero chocó más en la condición más dura; en un examen nuevo con el doble de escenarios esos choques no se repiten, y la mejora se queda en 1,2 puntos.

**La pregunta.** El mejor modelo imagina la maniobra con cada una de las 80 políticas de su reserva y sigue la que mejor acaba. Esas 80 se entrenaron con la receta antigua. ¿Mejora si se le dan candidatas mejores?

**Qué se prueba.** Solo cambia qué políticas hay en la reserva; el resto del planificador no se toca.

| Variante | Reserva | Políticas |
|---|---|---|
| Referencia | La de hoy (octava ronda) | 80 |
| Más y mejores | La de hoy + las 10 de la receta nueva con 4 veces más datos | 90 |
| Control | La de hoy + 10 de la receta nueva con los datos de siempre (solas no son mejores que las antiguas) | 90 |
| Todas | La de hoy + las 20 | 100 |
| Pocas y buenas | Solo las 10 mejores nuevas y las 10 de parcelas oblicuas | 21 |

- **El control** distingue dos explicaciones: si gana lo mismo que "más y mejores", lo que cuenta es tener más políticas, no que sean mejores.
- **"Pocas y buenas"** pregunta si una reserva cuatro veces menor basta cuando las políticas son buenas. Decidiría más deprisa.

**Cómo se elige, fijado antes de lanzar.**

- **Con el conjunto de desarrollo,** no con el examen: 600 escenarios generados igual que el examen pero con otro azar. Es la primera vez que se usa.
- **Gana** la variante que más maniobras completa, de media entre perturbaciones medias y la condición con ruido de sensores y dinámica desconocida. Si dos quedan a menos de medio punto, la de menos políticas.
- **Solo pasa al examen** si supera a la reserva de hoy en al menos 1,5 puntos, sin chocar más y decidiendo en menos de 500 ms.
- **En el examen, una sola vez:** se da por bueno si gana al menos 1,5 puntos en una de las dos condiciones con p < 0,05, sin perder más de 1 en la otra y sin chocar más.
- **Si no pasa,** es un resultado negativo y el examen no se toca.

**Resultado con el conjunto de desarrollo: gana la reserva de "pocas y buenas".**

Maniobras posibles completadas, de media entre las dos condiciones:

| Variante | Políticas | Completadas | Frente a la referencia | Tiempo por decisión |
|---|---|---|---|---|
| Referencia (octava ronda) | 80 | 92,3 % | – | 251–287 ms |
| Más y mejores | 90 | 94,6 % | +2,3 | 274–337 ms |
| Control | 90 | 92,6 % | +0,4 | 283–295 ms |
| Todas | 100 | 94,7 % | +2,4 | 287–331 ms |
| **Pocas y buenas** | **21** | **94,9 %** | **+2,6** | 214–224 ms |

- **Cuenta que las políticas sean mejores, no que haya más:** el control, con 10 políticas más pero no mejores, no gana nada.
- **Bastan 21 políticas si son buenas:** rinden como 90 o 100, y la regla elige la reserva más pequeña.
- **La mejora está en las maniobras largas:** en las de 4 o 5 tramos pasa del 61 % al 80 %.
- **Pasa al examen** con la regla fijada.

**Confirmación en el examen: completa más maniobras, pero choca más en la condición más dura. No cumple el criterio.**

| Condición | Mejor modelo (80 políticas) | Pocas y buenas (21) | Diferencia | Escenarios con choque |
|---|---|---|---|---|
| **Perturbaciones medias** | 93,5 % | **96,3 %** | **+2,8** | 0,2 % → 0,0 % |
| **Ruido de sensores y dinámica desconocida** | 91,3 % | 92,2 % | +0,9 | **1,2 % → 3,3 %** |
| Sin perturbaciones | 96,9 % | 98,5 % | +1,7 | 0,0 % → 0,3 % |
| Perturbaciones máximas | 89,6 % | 89,8 % | +0,2 | 0,0 % → 0,2 % |
| Solo ruido de sensores | 92,4 % | 94,8 % | +2,4 | 1,0 % → 0,8 % |
| Solo dinámica desconocida | 91,5 % | 94,8 % | +3,3 | 1,5 % → 1,3 % |

- **Veredicto: no se adopta.** Gana lo exigido con perturbaciones medias (p = 0,0007), pero con ruido y dinámica desconocida a la vez choca en 20 escenarios en lugar de 7, y el criterio no admitía chocar más. **El mejor modelo sigue siendo la octava ronda.**
- **El exceso de choques es real en el examen** (p = 0,007) y solo aparece cuando se juntan las dos dificultades. Con cada una por separado choca lo mismo que el mejor modelo.
- **Por qué:** es menos prudente. Se queda parado menos tiempo y deja menos maniobras sin terminar; unas las completa y otras las estrella, sobre todo en calles estrechas.
- **El conjunto de desarrollo no lo avisó:** allí chocó menos que el mejor modelo (7 escenarios frente a 11). Juntando los dos conjuntos la diferencia no es concluyente (27 frente a 18, p = 0,15).
- **Un defecto del criterio:** el margen admitido para los choques (3 escenarios de 600) era menor que lo que cambia el propio mejor modelo de un conjunto a otro. Se fijó así antes de mirar, y el veredicto se mantiene.
- **Lo que sí queda:**
  - *Mejores políticas hacen mejor al planificador.* Completa más maniobras en 4 de las 6 condiciones, sobre todo las largas (79 % frente a 73 % en las de 4 o 5 tramos).
  - *Con un cuarto de las políticas* decide entre un 15 % y un 35 % más rápido (179–215 ms).
  - *La seguridad en la condición más dura no viene dada:* las políticas nuevas son más atrevidas y el planificador no lo compensa.
- **Qué no se hace:** probar ahora en el examen las otras variantes sería elegir con el examen. Para seguir hace falta un examen nuevo.

**Réplica en un examen nuevo y mayor (26 de noviembre).**

- **Por qué:** el examen dice que la reserva pequeña choca más en la condición más dura y el conjunto de desarrollo dice lo contrario. Con 600 escenarios y entre 7 y 20 choques no se puede saber.
- **Examen nuevo:** 1 200 escenarios, generados igual que el anterior pero con otro azar. No se había usado para nada.
- **Qué se compara con el mejor modelo:** la reserva pequeña (21 políticas) y, como segunda candidata, "más y mejores" (90), que conserva las políticas antiguas por si son las que dan la prudencia.
- **Criterio, fijado antes de generar el examen:**
  - *Completa más:* al menos 1,5 puntos más en una de las dos condiciones principales, con p < 0,025, sin perder más de 1 en la otra.
  - *No choca más:* con un 95 % de confianza, choca como mucho en 1 punto más de escenarios (12 de 1 200) en las dos condiciones.
  - *Se adopta* como mejor modelo la que cumpla las dos cosas; si cumplen las dos, la pequeña.
- **El resultado del examen anterior se mantiene** como está. Esta réplica decide si se adopta algo.

**Resultado de la réplica: ninguna de las dos reservas nuevas cumple el criterio. El mejor modelo sigue siendo la octava ronda.**

Examen nuevo de 1 200 escenarios (1 073 posibles). Maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Condición | Mejor modelo (80 políticas) | Reserva pequeña (21) | "Más y mejores" (90) |
|---|---|---|---|
| **Perturbaciones medias** | 92,1 % (0,2 %) | 93,3 % (0,2 %) | 93,7 % (0,2 %) |
| **Ruido de sensores y dinámica desconocida** | 89,0 % (1,6 %) | 90,1 % (1,7 %) | 90,8 % (1,9 %) |
| Sin perturbaciones | 94,6 % (0,5 %) | 96,6 % (0,1 %) | 96,6 % (0,2 %) |
| Perturbaciones máximas | 85,7 % (0,2 %) | 86,4 % (0,2 %) | 87,7 % (0,2 %) |
| Solo ruido de sensores | 91,6 % (0,3 %) | 92,5 % (0,4 %) | 93,3 % (0,4 %) |
| Solo dinámica desconocida | 89,5 % (1,0 %) | 91,3 % (1,2 %) | 91,4 % (1,2 %) |

- **La reserva pequeña no completa lo bastante:** gana 1,2 y 1,1 puntos en las dos condiciones principales, y hacían falta 1,5 con p < 0,025. En choques sí cumple.
- **"Más y mejores" completa lo bastante** (+1,6 y +1,8, p = 0,008 y 0,011), **pero no llega a demostrar que no choca más:** con un 95 % de confianza podría chocar hasta en 1,03 puntos más de escenarios, y el margen fijado era 1. Se queda fuera por muy poco, y fuera se queda.
- **Los choques de más del examen anterior no se repiten:** la reserva pequeña choca aquí en 20 escenarios de 1 200 en la condición más dura, y el mejor modelo en 19. Lo más probable es que aquello fuera azar: juntando los tres conjuntos de escenarios, la diferencia no es concluyente (47 choques frente a 37, p = 0,25).
- **La mejora existe, pero es pequeña:** las dos reservas nuevas ganan en las 6 condiciones, entre 0,7 y 2 puntos. En el examen anterior había salido el doble.
- **Sigue estando en las maniobras largas:** en las de 4 o 5 tramos completan el 67 % frente al 60 % del mejor modelo.
- **21 políticas rinden como 80** y deciden en unos 205–230 ms en lugar de 285–315.
- **El examen nuevo es algo más duro:** el mejor modelo completa aquí el 92,1 % con perturbaciones medias (93,5 % en el anterior) y el 85,7 % con las máximas (89,6 %). Tiene más maniobras largas, y en ellas el mejor modelo baja del 73 % al 60 %.
- **Qué significa.** Políticas mejores ayudan al planificador, pero poco: 1–2 puntos de los 8 que le faltan con perturbaciones medias. Lo que queda por ganar está en las maniobras largas y en la condición más dura. Que eso no vaya a salir solo de entrenar mejor las políticas es una lectura de estos números, no algo que se haya medido.

### 26 de noviembre (tarde): modelo del mundo híbrido, primer paso (experimento 16)

> **En breve:** empieza la vía 1: que el vehículo aprenda por sí mismo, sin etiquetas, la parte de su movimiento que el modelo escrito a mano no explica, y que sepa cuánto fiarse de lo que imagina. Antes de construir nada se ha medido **el techo**: cuánto ganaría el planificador si su modelo interno fuera perfecto. **Resultado: con la dinámica desconocida normal, casi nada (1 punto); con el doble, 5 puntos y pasar de chocar en el 4,8 % de los escenarios al 0,7 %.** La vía 1 se mide, por tanto, como aguante ante una dinámica más fuerte. **El modelo híbrido está construido y probado: aprende sin etiquetas cómo responde el volante y con dinámica ×1,5 choca en menos de la mitad de escenarios (del 3,7 % al 1,7 %), pero no completa más maniobras y con ruido de sensores pierde 2,4 puntos. No cumple el criterio fijado; el examen no se ha tocado.**

**Qué imagina hoy el mejor modelo.**

- Una física escrita a mano (el modelo de bicicleta con sus retardos y el cambio de marcha).
- Un filtro que identifica 10 números del vehículo mientras conduce, con ecuaciones que ya conoce.
- Una corrección sencilla, de 7 coeficientes, que ajusta en cada maniobra a partir de sus propios errores de predicción. Es lo único aprendido sin etiquetas que le suma maniobras.
- **Lo que le falta:** no trae nada aprendido antes de conducir, no corrige cómo responden el volante ni la velocidad, y no sabe cuánto fiarse de su corrección, del ruido ni de su posición.

**El plan, en cuatro partes.**

| Parte | Qué |
|---|---|
| **A. El techo** | Cuánto ganaría el planificador con un modelo interno perfecto. No entrena nada |
| **B. El modelo híbrido** | La física más una red pequeña que predice lo que la física no explica a partir de lo ocurrido en los últimos segundos, y que da su incertidumbre. Aprende sin etiquetas: solo tiene que predecir el estado siguiente |
| **C. Dentro del planificador** | Imaginar con ese modelo. Se elige con el conjunto de desarrollo y se confirma una vez en un examen |
| **D. Incertidumbre de la posición** | Que el planificador deje más margen cuando sabe menos, por los errores de GPS que duran |

**Parte A: el techo.** Fijada antes de lanzar.

- **Qué es:** el mismo planificador, pero imaginando con el vehículo real y toda su dinámica, incluida la que nadie conoce. Es una referencia imposible en la práctica; sirve para saber cuánto hay que ganar.
- **Con qué se mide:** el conjunto de desarrollo, no el examen. Cinco condiciones: perturbaciones medias; dinámica desconocida normal, ×1,5 y ×2; y dinámica desconocida con ruido de sensores.
- **"Hay margen"** en una condición si el techo completa al menos 1,5 puntos más (p < 0,05) o choca en menos escenarios (p < 0,05).
- **Cómo se leerá:**
  - margen con la dinámica desconocida normal: el objetivo del modelo híbrido es recuperar al menos la mitad;
  - margen solo con dinámica más fuerte: la vía 1 se medirá como aguante, y se dirá así;
  - sin margen: en este simulador el modelo de la dinámica no es lo que limita, y la vía 1 se reorienta a la incertidumbre de la posición o se pasa a la vía 2.
- **Comprobado con pruebas:** el simulador interno reproduce paso a paso el entorno también con la dinámica desconocida, y lo que el planificador imagina con el modelo perfecto es lo que ocurre.
- **Lo que el techo no dice:** es un modelo perfecto de la dinámica desconocida que escribimos nosotros. No dice nada del vehículo real.

**Resultado del techo: el modelo de hoy ya está cerca de lo máximo con la dinámica desconocida normal; el margen aparece cuando es más fuerte, y es sobre todo de seguridad.**

Conjunto de desarrollo (537 maniobras posibles). Completadas y, entre paréntesis, escenarios con choque:

| Condición | Mejor modelo | Con un modelo interno perfecto | Diferencia |
|---|---|---|---|
| Perturbaciones medias | 93,1 % (0,3 %) | 94,0 % (0,0 %) | +0,9 |
| Dinámica desconocida normal | 91,4 % (1,2 %) | 92,6 % (0,2 %) | +1,1 |
| Dinámica desconocida ×1,5 | 88,1 % (3,7 %) | 91,1 % (0,2 %) | **+3,0** |
| Dinámica desconocida ×2 | 83,1 % (4,8 %) | 88,5 % (0,7 %) | **+5,4** |
| Normal, con ruido de sensores | 91,4 % (1,8 %) | 92,6 % (0,8 %) | +1,1 |

- **Con la dinámica desconocida normal no hay margen que se pueda demostrar:** 1,1 puntos, dentro del azar. La corrección sencilla que el vehículo ya aprende mientras conduce hace casi todo lo que se puede hacer.
- **Con el doble sí:** un modelo perfecto completa 5,4 puntos más y pasa de chocar en el 4,8 % de los escenarios al 0,7 %. Con ×1,5, 3 puntos y del 3,7 % al 0,2 %.
- **Lo que se gana es sobre todo no chocar.** Es lo que cabía esperar: imaginar bien sirve para no meterse donde no se cabe.
- **Ni el modelo perfecto lo recupera todo:** con el doble de dinámica desconocida se queda en el 88,5 %. Lo que falta ya no es del modelo: las políticas no saben hacer la maniobra con un vehículo tan distinto.
- **Cómo queda la vía 1, según lo fijado:** el modelo híbrido se medirá como **aguante ante una dinámica más fuerte** (×1,5 y ×2), no como mejora en las condiciones de siempre. Objetivo: recuperar al menos la mitad del margen, es decir, con el doble de dinámica desconocida 2,7 puntos más y chocar en menos del 2,7 % de los escenarios, sin perder nada en las condiciones normales.
- **Para el vehículo real** importa más de lo que parece aquí: no se sabe cuánto se parece el Twizy al simulador, y esto mide qué pasa cuando se parece poco.

**De dónde sale el margen** (sin ejecutar nada: se sabe qué efectos desconocidos tenía cada escenario).

- **Lo que cuesta maniobras es lo que la corrección de hoy no puede describir:** que el volante tenga el tope más corto a un lado (12 puntos menos cuando ocurre) o gire más despacio de lo previsto (8 puntos menos).
- **Lo que hace chocar es avanzar más de lo que marcan las ruedas:** choca en el 8,4 % de los escenarios con ese efecto y en el 1,3 % sin él. La corrección de hoy sí puede describirlo, pero tarda 2 segundos en empezar, y mientras tanto el planificador imagina con plena confianza.
- De ahí salen las dos piezas del modelo híbrido: imaginar teniendo en cuenta lo que aún no se sabe, y una corrección que alcance también al volante y a la velocidad.

**Primera pieza, sola: que la imaginación refleje lo que aún no se sabe. No cumple.**

Cada vehículo imaginado lleva una versión distinta de la corrección, sacada de lo que se sabe de ella en ese momento. No entrena nada.

| Condición | Mejor modelo | Con esa incertidumbre | Diferencia | Choques |
|---|---|---|---|---|
| Perturbaciones medias | 93,1 % | 92,6 % | −0,6 | 0,3 % → 0,3 % |
| Dinámica desconocida normal | 91,4 % | 88,8 % | **−2,6** | 1,2 % → 1,3 % |
| Dinámica desconocida ×1,5 | 88,1 % | 85,8 % | −2,2 | 3,7 % → 2,8 % |
| Dinámica desconocida ×2 | 83,1 % | 82,5 % | −0,6 | 4,8 % → 3,3 % |
| Normal, con ruido de sensores | 91,4 % | 88,1 % | **−3,4** | 1,8 % → 1,3 % |

- **Choca algo menos con dinámica fuerte, pero no lo bastante,** y a cambio pierde maniobras en las condiciones normales, casi todas largas.
- **Por qué:** los vehículos imaginados dejan de estar de acuerdo entre sí, y en una maniobra larga casi nunca acaban bien todos. El planificador prefiere entonces parar. Lo ancho que es ese desacuerdo se fijó a mano hace días, y es demasiado para lo que de verdad ocurre.
- **Qué se aprende:** la incertidumbre solo ayuda si tiene el tamaño correcto. Es el mismo resultado que puntuar con el peor caso (17 de noviembre).

**Segunda pieza: la corrección con una base aprendida.**

- **Qué es:** lo que la física no explica de cada paso se escribe como una suma de funciones. Hoy son 7, escritas a mano. Ahora se añaden las que da una red pequeña entrenada antes de conducir, y también para la respuesta del volante y de la velocidad. Mientras conduce, el vehículo sigue ajustando solo unos coeficientes.
- **Cómo aprende la red:** sin etiquetas. Se le enseñan 25 000 vehículos simulados que se apartan de la física de maneras generadas al azar, y tiene que predecir cómo se moverá cada uno después de haberlo visto unos segundos.
- **Lo que no ha visto:** los efectos desconocidos del examen no están en ese entrenamiento tal como están escritos allí. Con ellos se mide si lo aprendido vale para algo nuevo.
- **Comprobado:** sin la red, el modelo nuevo coincide exactamente con la corrección de hoy.

**Resultado de la base aprendida: predice mejor el volante y choca menos con dinámica fuerte, pero no cumple el criterio.**

*Cómo predice lo que no ha visto* (la dinámica desconocida del examen ×2, con vehículos generados aparte; error al predecir un paso después de ver 20):

| Qué predice | Sin corrección | Corrección de hoy | Base aprendida |
|---|---|---|---|
| Desplazamiento | 6,7 mm | 1,4 mm | 1,4 mm |
| Giro | 0,0039 rad | 0,0027 rad | 0,0027 rad |
| Respuesta del volante | 0,011 rad | no la corrige | **0,0056 rad** |

- **La parte nueva se transfiere a efectos que no ha visto:** la mitad de error en la respuesta del volante.
- **En desplazamiento y giro la red no añade nada** a las 7 funciones escritas a mano.

*Dentro del planificador* (conjunto de desarrollo; diferencia de maniobras frente al mejor modelo y, entre paréntesis, escenarios con choque):

| Condición | Mejor modelo | Base aprendida | Base aprendida con incertidumbre | Techo |
|---|---|---|---|---|
| Perturbaciones medias | 93,1 % (0,3 %) | 0,0 (0,5 %) | −5,6 (0,3 %) | +0,9 (0,0 %) |
| Dinámica desconocida normal | 91,4 % (1,2 %) | −0,6 (1,0 %) | −5,4 (0,7 %) | +1,1 (0,2 %) |
| Dinámica desconocida ×1,5 | 88,1 % (3,7 %) | 0,0 (**1,7 %**) | −5,4 (1,3 %) | +3,0 (0,2 %) |
| Dinámica desconocida ×2 | 83,1 % (4,8 %) | +1,1 (3,3 %) | −3,7 (2,5 %) | +5,4 (0,7 %) |
| Normal, con ruido de sensores | 91,4 % (1,8 %) | **−2,4** (1,7 %) | −10,1 (1,3 %) | +1,1 (0,8 %) |

- **Veredicto: no cumple.** El objetivo era recuperar la mitad del margen (con ×2, 2,7 puntos más y chocar en menos del 2,7 %) sin perder en las condiciones normales. No completa más maniobras y con ruido de sensores pierde 2,4 puntos. **El examen no se ha tocado y el mejor modelo sigue siendo la octava ronda.**
- **Lo que sí consigue:** con dinámica ×1,5 choca en menos de la mitad de escenarios (de 22 a 10; ninguno nuevo y 12 menos), sin perder maniobras cuando no hay ruido de sensores.
- **Con incertidumbre choca todavía menos, pero se vuelve tímido:** pierde entre 4 y 10 puntos. Ocurre lo mismo con la incertidumbre fijada a mano que con la aprendida.
- **Un fallo mío por el camino:** la primera versión perdía 8 puntos con ruido de sensores porque la corrección nueva no tenía en cuenta ese ruido al ajustarse, como sí hace la de hoy. Corregido, con una prueba que lo detecta; aun así quedan 2,4 puntos de pérdida cuya causa no está aclarada.
- **Un segundo entrenamiento** (dejando que la red se exija más precisión) no cambió nada.
- **Qué significa.**
  - Aprender sin etiquetas cómo responde el volante sirve para algo que no se ha visto, y eso es nuevo en el trabajo. Pero predecir mejor no basta para completar más: ni el modelo perfecto pasaba de 3–5 puntos, y a la red le queda error justo cuando el volante llega al tope.
  - Saber cuánto fiarse de lo imaginado da seguridad a costa de maniobras. Con este planificador, que promedia entre vehículos imaginados, no se ha encontrado el punto medio.
  - En este simulador, por tanto, el modelo de la dinámica no es por donde se gana más.

**Parte D: que el planificador deje margen cuando su posición es dudosa (26 de noviembre).**

- **El problema** (medido el 25 de noviembre): con errores de GPS que duran, el mejor modelo choca en el 2,8 % de los escenarios, y en el 5,2 % si además hay dinámica desconocida.
- **Qué pasa en esos choques** (mirando los resultados que ya había):
  - ocurren al final, a unos 2 m del objetivo, al entrar en la calle de destino;
  - casi siempre contra una fila o el borde lateral, y en calles estrechas;
  - son maniobras que sin errores de GPS se completaban pasando a 4–14 cm de las filas, cuando lo normal son 30 cm.
- **Por qué:** el planificador da su posición por exacta. Un plan que pasa a 4 cm de una fila le parece tan seguro como uno que pasa a 30.
- **Qué se prueba:**
  - *Posición dudosa:* los vehículos que imagina parten de posiciones ligeramente distintas (3 cm de error típico, lo que se le declara del GPS). Un plan que solo cabe si la posición es exacta deja de puntuar como seguro.
  - *Retraso:* la posición llega 0,1 s tarde; se adelanta ese tiempo antes de imaginar.
  - Las dos cosas juntas.
- **Criterio, fijado antes de lanzar:** con el conjunto de desarrollo, chocar en menos escenarios que el mejor modelo (p < 0,05) sin perder más de 1 punto de maniobras, y sin estropear nada cuando el error declarado no existe. La que cumpla se confirma una sola vez en el examen de 1 200 escenarios.

**Resultado de la parte D: ni imaginar con la posición dudosa ni adelantar el retraso reducen los choques.**

Conjunto de desarrollo. Maniobras completadas y, entre paréntesis, escenarios con choque:

| Condición | Mejor modelo | Adelantar el retraso | Posición dudosa | Las dos |
|---|---|---|---|---|
| Errores de GPS | 89,2 % (3,8 %) | 89,4 % (3,8 %) | 89,6 % (3,7 %) | 89,6 % (3,0 %) |
| Errores de GPS y dinámica desconocida | 88,1 % (3,8 %) | 88,6 % (3,5 %) | 88,8 % (3,3 %) | 87,7 % (3,5 %) |
| Errores de GPS ×2 | 82,5 % (8,5 %) | 80,4 % (9,8 %) | 84,0 % (8,2 %) | 83,1 % (8,8 %) |

- **Veredicto: resultado negativo.** Ninguna variante choca en menos escenarios que el mejor modelo de forma que se distinga del azar. El examen no se ha tocado.
- **Tampoco estropean nada:** no pierden maniobras, ni siquiera cuando se declara un error que no existe.

- **Por qué no funciona** (reconstruyendo el error de GPS de cada episodio, sin ejecutar nada):
  - *No son los saltos del GPS.* Fue mi primera sospecha y los datos la descartan: con la magnitud normal se choca igual con salto (3,9 %) que sin él (3,8 %).
  - *Es el error lento, que es justo lo que se le había declarado:* se choca cuando es algo mayor de lo normal (5 cm frente a 3,7 cm).
  - *Imaginar con ese error no basta* porque en una calle estrecha no hay un plan con más holgura entre el que elegir. El planificador solo puede entrar o no entrar, y sigue entrando.
- **Qué significa.** Con solo GPS y un error de unos centímetros que dura, las calles más estrechas son una apuesta, y planificar con más cuidado no lo arregla. Haría falta que el vehículo viera las filas, o aceptar que no entre en las calles demasiado estrechas para su error de posición. Ninguna de las dos cosas se ha probado.
- **Balance de la vía 1** (experimento 16), todo con el conjunto de desarrollo y sin tocar el examen:
  - el techo dice que un modelo interno mejor solo se nota con dinámica desconocida fuerte, y sobre todo en choques;
  - la base aprendida predice mejor el volante ante efectos que no ha visto y baja los choques con dinámica ×1,5, pero no completa más y pierde con ruido de sensores;
  - dar incertidumbre a la corrección quita choques a costa de muchas maniobras;
  - el margen ante errores de GPS no cambia nada.
  - **Lectura:** en este simulador el modelo escrito a mano ya es casi exacto por construcción, así que deja poco sitio a un modelo aprendido. Donde se pierden maniobras es en las largas (dos de cada tres fallos), y eso no es cosa del modelo interno sino de las candidatas entre las que se elige.

### 26 de noviembre (tarde): políticas a propósito para las maniobras largas (experimento 17)

> **En breve:** dos de cada tres fallos del mejor modelo son maniobras largas, de 4 o 5 tramos, y las políticas apenas las practican al entrenar: son solo el 8 % de sus escenarios. Se entrenan 10 políticas que practican únicamente maniobras largas y se añaden a la reserva del planificador. **Resultado: en un examen nuevo de 1 200 escenarios el planificador con las especialistas completa entre 3 y 4,7 puntos más que el mejor modelo en las seis condiciones (96,2 % frente a 93,0 % con perturbaciones medias), sobre todo por las maniobras largas (del 67 % al 79 %). No se adopta todavía: en la condición más dura no queda demostrado que no choque más, y los choques de más están en los escenarios imposibles, que ahora intenta.**

**Por qué esto y no otra cosa.**

- El mejor modelo completa más del 90 % de las maniobras cortas y el 60 % de las largas. En el examen de 1 200 escenarios, 55 de sus 85 fallos son largas.
- Hasta ahora lo que ha subido ese 60 % son mejores candidatas entre las que elegir (67 % con las políticas de la receta nueva), no un modelo interno mejor.
- De los 1 936 escenarios con los que se entrena, solo 157 son maniobras largas.

**Qué se hace.**

- **Una biblioteca nueva solo de maniobras largas:** se sortean 9 000 escenarios como los de siempre y se guardan los de 4 o 5 tramos (unos 700).
- **10 políticas especialistas:** cada una parte de una política de la receta nueva y sigue entrenando 20 millones de pasos solo con esa biblioteca.
- **Se añaden a tres reservas** del planificador (la de hoy, la de hoy con las políticas nuevas y la pequeña de 21) y cada una se compara con la misma reserva sin las especialistas.

**Criterio, fijado antes de lanzar.**

- **La pregunta:** en las maniobras largas del conjunto de desarrollo, ¿completa más la reserva con especialistas que la misma sin ellas (p < 0,05)?
- **Para confirmar en un examen:** la mejor de las tres tiene que superar al mejor modelo en al menos 1,5 puntos sin chocar más. El examen sería uno nuevo de 1 200 escenarios, porque el anterior ya se usó para comparar reservas.
- **Si no,** resultado negativo y no se toca ningún examen.

**Resultado con el conjunto de desarrollo (27 de noviembre): las especialistas suben las maniobras largas del 61 % al 88 %.**

- **Lo entrenado:** la biblioteca nueva tiene 684 maniobras largas. Las 10 políticas tardaron entre 40 y 60 minutos cada una.
- **Las políticas solas:** en maniobras largas completan el **65,6 %**, frente al 39,0 % de las políticas de las que parten (p < 0,0001). En el total pierden algo (66,4 % frente a 70,3 %), porque ya no practican las cortas.
- **En la reserva del planificador** (maniobras completadas; entre paréntesis, solo las largas):

| Reserva | Políticas | Perturbaciones medias | Ruido de sensores y dinámica desconocida |
|---|---|---|---|
| La de hoy (octava ronda) | 80 | 93,1 % (61,0 %) | 91,4 % (62,7 %) |
| La de hoy + especialistas | 90 | 96,8 % (**88,1 %**) | 94,4 % (78,0 %) |
| La de hoy + políticas nuevas + especialistas | 100 | **97,2 %** (89,8 %) | **95,3 %** (78,0 %) |
| Pequeña + especialistas | 31 | 96,1 % (84,7 %) | 94,8 % (78,0 %) |

- **La pregunta del experimento: sí, ayudan.** En las maniobras largas, la reserva con especialistas acierta sola en 48 escenarios y la misma sin ellas en 8 (p < 0,0001).
- **Sobre la reserva de hoy no pierde ni una maniobra larga** y gana 16 con perturbaciones medias.
- **Ninguna choca más** que el mejor modelo.
- **Elegida con la regla fijada:** la de 100 políticas, 4,0 puntos por encima del mejor modelo de media (hacían falta 1,5). **Pasa al examen nuevo,** que se está generando.
- **Cautela:** es el conjunto de desarrollo, que se ha usado ya para varias decisiones. El número que cuenta es el del examen nuevo.

**Confirmación en el examen nuevo (27 de noviembre): completa bastante más en todas las condiciones, pero no pasa la condición de choques.**

Examen nuevo de 1 200 escenarios (1 061 posibles), usado esta única vez. Maniobras completadas y, entre paréntesis, escenarios con choque:

| Condición | Mejor modelo (octava ronda) | Con especialistas (100 políticas) | Diferencia |
|---|---|---|---|
| **Perturbaciones medias** | 93,0 % (0,1 %) | **96,2 %** (0,2 %) | **+3,2** |
| **Ruido de sensores y dinámica desconocida** | 89,3 % (2,2 %) | **93,4 %** (2,7 %) | **+4,1** |
| Sin perturbaciones | 95,3 % (0,4 %) | 98,3 % (0,2 %) | +3,0 |
| Perturbaciones máximas | 87,1 % (0,2 %) | 90,7 % (0,2 %) | +3,6 |
| Solo ruido de sensores | 91,9 % (1,2 %) | 95,1 % (1,1 %) | +3,2 |
| Solo dinámica desconocida | 89,9 % (1,4 %) | 94,6 % (1,3 %) | +4,7 |

- **Completa más: sí, y sin dudas.** Entre 3 y 4,7 puntos en las seis condiciones (p < 0,0001 en todas). Es la mayor mejora desde el experimento 10.
- **En las maniobras largas** pasa del 67 % al 79 % con perturbaciones medias y del 51 % al 72 % en la condición más dura.
- **La mejora no se encogió** al pasar del conjunto de desarrollo al examen.
- **No choca más: no queda demostrado.** En la condición más dura choca en 32 escenarios frente a 27. La diferencia no se distingue del azar (p = 0,51), pero el criterio pedía demostrar que no choca más de 1 punto de más, y con un 95 % de confianza podría llegar a 1,25.
- **Veredicto según lo fijado: no se adopta como mejor modelo.** La octava ronda lo sigue siendo.
- **Dónde están los choques de más: en los escenarios imposibles.**
  - En los escenarios posibles choca igual o menos que el mejor modelo (22 frente a 25 en la condición más dura).
  - En los imposibles choca más: 10 frente a 2 en la condición más dura, y 16 escenarios frente a 5 juntando las seis condiciones (p = 0,03).
  - El mejor modelo, cuando la maniobra no se puede hacer, se queda parado hasta agotar el tiempo. Con las especialistas el planificador lo intenta, y con ruido y dinámica desconocida a veces choca.
- **Qué significa.** Entrenar políticas justo donde todas fallaban funciona, y mucho. Pero una reserva más capaz es también más atrevida, y "saber que no se puede" empeora. Es un defecto concreto y localizado, no una pérdida general de seguridad.

**Segunda parte: que no intente lo imposible (27 de noviembre, lanzada).**

- **Lo que se ha mirado antes de tocar nada:**
  - Los choques en escenarios imposibles ocurren pronto, la mitad en el primer tramo de la maniobra. No es que el planificador se meta en maniobras interminables.
  - En el conjunto de desarrollo ese exceso de choques **no aparece** (2 frente a 3 del mejor modelo). Puede que el del examen sea en parte azar, y con tan pocos casos el conjunto de desarrollo no sirve para elegir un arreglo.
- **Por eso se ha generado un conjunto específico:** 800 escenarios al límite, de los que la mitad se esperan imposibles.
- **Lo primero es comprobar si el defecto se repite ahí.** Si no se repite, no se arregla nada: lo que tocaría es volver a comparar la seguridad con más escenarios.
- **El arreglo que se prueba, si se repite:** hoy el planificador sigue un plan si de media acaba bien, aunque falle con 2 de los 5 vehículos que imagina. Se le exige que acabe bien con 4 o con los 5, siempre o solo para arrancar.
- **Regla fijada:** vale la variante que quite el defecto sin costar más de 1 punto de maniobras, y se confirma una sola vez en otro examen nuevo.

**Resultado de la segunda parte: el defecto es real y no se ha encontrado un arreglo barato.**

- **Se repite** en 800 casos al límite: en los 425 imposibles, con ruido y dinámica desconocida, el planificador con especialistas choca en 22 y el mejor modelo en 4 (p = 0,0001).
- **Exigir que el plan acabe bien con 4 de los 5 vehículos imaginados** lo reduce a 10, pero cuesta 4,8 puntos de maniobras (se admitía 1). Las demás variantes, o no quitan los choques, o cuestan todavía más.
- **Veredicto: resultado negativo.** El mejor modelo sigue siendo la octava ronda; el examen nuevo no se ha generado.
- **Qué significa:** con ruido y dinámica desconocida, las especialistas no distinguen bien una maniobra larga difícil de una imposible, y pedir más acuerdo las frena en las dos.

### 28 de noviembre: las tres vías que quedaban (experimentos 18, 19 y 20)

> **En breve:** el objetivo es que el vehículo use un modelo aprendido por él mismo y no solo uno escrito a mano. El experimento 16 mostró que en nuestro simulador eso tiene poco margen. Quedaban tres caminos y se han probado los tres en un día, cada uno con sus criterios escritos antes de lanzar. Ninguno cambia el mejor modelo. Dos dejan resultados que importan: fuera de nuestro simulador el mejor modelo choca bastante más, y un modelo aprendido de "qué maniobras son posibles" arregla el defecto de las políticas especialistas, aunque no pasa el criterio de seguridad por muy poco.

**Vía 1 · Fuera de nuestro simulador (experimento 20).**

- **Por qué.** El planificador imagina con la misma física con la que se mueve el vehículo en nuestro simulador. Por eso su modelo escrito a mano ya es casi exacto y un modelo aprendido no tiene nada que ganar. Hacía falta un mundo que no hubiéramos escrito nosotros.
- **Qué se ha hecho.** El mismo vehículo, el mismo viñedo y las mismas reglas, pero el vehículo se mueve en MuJoCo, un motor de física de código abierto: un sólido de 560 kg con cuatro ruedas que ruedan y deslizan, dirección en las delanteras, tracción en las traseras, agarre limitado y pendiente. No se ha reentrenado nada: las políticas, el filtro y el planificador no saben nada de esta física.
- **Tres terrenos:** firme y llano; de campo (agarre 0,5–0,9 y hasta 6° de pendiente); y de campo difícil (agarre 0,3–0,6 y 4–10°).
- **Resultado** (conjunto de desarrollo, 600 escenarios; maniobras posibles completadas y escenarios con choque):

  | Modelo | Firme | Campo | Campo difícil |
  |---|---|---|---|
  | Solución clásica | 47,7 % (44,5 %) | 48,2 % (46,8 %) | 51,2 % (42,2 %) |
  | Una política sola | 62,9 % (38,3 %) | 63,1 % (37,5 %) | 58,5 % (42,2 %) |
  | Mejor modelo (octava ronda) | 89,9 % (4,2 %) | 88,8 % (5,2 %) | 73,6 % (12,0 %) |
  | El mismo, sin la corrección que aprende mientras conduce | 90,9 % (3,8 %) | 90,9 % (4,8 %) | 83,1 % (11,0 %) |

- **El mejor modelo aguanta en maniobras, no en seguridad.** En nuestro simulador completa el 93,1 % y choca en el 0,3 % de los escenarios. En la otra física pierde 3–4 puntos en terreno firme o de campo, pero choca en el 4–5 %; en campo difícil completa el 73,6 % y choca en el 12 %.
- **Planificar sigue mereciendo la pena:** 26 puntos más que una política sola y 41 más que la solución clásica, y de 7 a 9 veces menos choques.
- **Lo que aprende sin etiquetas no ayuda aquí.** La corrección que el vehículo ajusta mientras conduce sumaba 3,3 puntos en nuestro simulador; en la otra física resta 5,8 (p < 0,0001), casi todo en campo difícil. No se sabe todavía por qué. La red del modelo híbrido del experimento 16 tampoco aporta.
- **Qué significa.** Por primera vez hay un banco de pruebas donde un modelo aprendido tiene margen de verdad (20 puntos de maniobras y 12 de choques en campo difícil). Y lo aprendido hasta ahora estaba hecho a la medida de nuestro simulador: fuera de él no se transfiere.
- **Lo que no es.** Sigue siendo un simulador, no el vehículo. No modela la deformación del neumático ni del suelo, y las magnitudes salen de la ficha del Twizy, no de medidas.

**Vía 2 · El modelo aprendido como seguridad (experimento 18).**

- **Por qué.** En el experimento 16, la red que corrige la física no completaba más maniobras, pero con dinámica más fuerte de lo previsto bajaba los choques a menos de la mitad. Perdía 2,4 puntos con ruido de sensores, y se sospechaba de la parte que corrige la posición.
- **Qué se ha hecho.** Usar la red solo para la respuesta del volante y de la velocidad (la posición se corrige como siempre), en dos versiones: la del experimento 16 tal cual y otra reentrenada con efectos de tipo "tope" (volante que no llega al final o que gira despacio).
- **Resultado: no cumple.** Con dinámica ×1,5 y ×2 choca en 26 escenarios menos y 5 más que el mejor modelo (p = 0,0002). Pero con ruido de sensores pierde 2,8 puntos, y se admitía 1. La versión con topes es igual o peor.
- **La sospecha era falsa:** quitar la parte de la posición no arregla nada. El problema está en la propia corrección del volante y la velocidad, que se ajusta con medidas que llevan ruido.

**Vía 3 · Aprender qué maniobras son posibles (experimento 19).**

- **Por qué.** Las políticas especialistas en maniobras largas (experimento 17) dieron la mayor mejora desde que existe el planificador, pero no se adoptaron: donde la maniobra es imposible, la intentan y chocan (22 escenarios frente a 4). Exigirles más prudencia siempre costaba 4,8 puntos.
- **La idea:** que el vehículo aprenda a reconocer cuándo la maniobra no cabe y sea prudente solo ahí.
- **El modelo.** Una red pequeña que, con la geometría del viñedo y el vehículo, da la probabilidad de que la maniobra se pueda hacer. Se entrena con 6 600 escenarios sorteados y la respuesta que da para cada uno la búsqueda exhaustiva del planificador clásico. Acierta el 92,5 % de los casos al límite. Mientras conduce no conoce el vehículo: promedia sobre los que el filtro cree posibles.
- **Antes de ejecutar nada se midió el techo:** sabiendo de verdad qué escenarios son imposibles, el defecto desaparece sin perder ninguna maniobra.
- **Elección** (conjuntos de desarrollo, dos tandas): la variante que no intenta la maniobra cuando la probabilidad baja de 0,3. Deja los choques en escenarios imposibles en 10 (22 sin el modelo; no se distingue del mejor modelo) y cuesta 0,8 puntos de maniobras.
- **Confirmación en un examen nuevo** (`eval_set_v5`, 1 200 escenarios que nadie había usado, una sola vez):

  | Condición | Mejor modelo | Con especialistas y modelo de lo posible | Choques |
  |---|---|---|---|
  | Perturbaciones medias | 91,8 % | **95,2 %** | 0,2 → 0,1 % |
  | Ruido y dinámica desconocida | 89,4 % | **93,4 %** | 1,7 → 2,0 % |

  - **Completa más: sí,** entre 2,5 y 5,2 puntos en las seis condiciones medidas.
  - **El defecto de los escenarios imposibles ha desaparecido:** con ruido y dinámica desconocida choca en 5 de los 120 imposibles, igual que el mejor modelo. Sumando las seis condiciones choca en 38 escenarios donde el mejor modelo no, y el mejor modelo en 39 donde este no.
  - **No choca más: no queda demostrado.** En la condición más dura choca en 24 escenarios frente a 20. Esa diferencia no se distingue del azar (p = 0,59), pero el criterio pedía demostrar que no choca más de 1 punto de más, y el límite queda en +1,23.
  - **Veredicto según lo fijado: no se adopta.** El mejor modelo sigue siendo la octava ronda.
- **Qué significa.** El modelo aprendido de lo posible hace lo que se le pedía. Lo que frena la adopción es el criterio de seguridad: con 1 200 escenarios solo lo cumple un modelo que choque igual o menos que el actual en esa condición concreta. Es la segunda vez seguida que un candidato con 3–5 puntos más se queda fuera por 4 choques. Si ese criterio es el adecuado es una decisión para los directores, no algo que se deba cambiar con el resultado delante.
- **Un matiz sobre la palabra "aprendido":** este modelo se entrena con respuestas que da el simulador (aprendizaje supervisado), no es autosupervisado.

**Balance respecto al objetivo de un modelo del mundo.**

- En nuestro simulador el modelo a mano deja poco sitio a uno aprendido (experimento 16), y lo aprendido como seguridad no sobrevive al ruido de sensores (experimento 18).
- Fuera de nuestro simulador sí hay sitio (experimento 20), pero las piezas aprendidas que tenemos no se transfieren.
- Lo aprendido que mejor ha funcionado hasta ahora no es un modelo de cómo se mueve el vehículo, sino de qué puede hacer (experimento 19).


### 30 de noviembre: un modelo del mundo latente entrenado en la otra física (experimento 21, terminado)

**Qué se ha pedido.** La vía 3 de la revisión del 25 de noviembre, en MuJoCo: un modelo del mundo aprendido de principio a fin, que imagina en un espacio latente, como referencia de "todo aprendido".

**Por qué ahora.** El experimento 20 mostró que en MuJoCo el mejor modelo choca en el 4–12 % de los escenarios y que ahí sí hay margen para algo aprendido. Los métodos más conocidos de aprendizaje por refuerzo con modelo (TD-MPC2, DreamerV3) imaginan en un espacio latente, y un revisor preguntará por ellos. El intento anterior (experimento 04) no era una prueba justa: miraba 2 s sin saber "cuánto falta desde aquí" y sin una política que propusiera órdenes.

**Qué es, en pocas palabras** (`experiments/21_latente/tdmpc.py`):

- **Un resumen aprendido del estado.** Una red convierte lo que el vehículo mide (más sus parámetros reales) en 128 números, el "latente".
- **Un modelo que imagina en ese resumen.** Otra red predice el latente siguiente para cada orden, y otras predicen la recompensa y si el episodio acaba (por choque o por llegar).
- **Un valor.** Tres redes estiman cuánto se va a ganar desde cada situación. Así basta imaginar 0,3 s: el resto lo dice el valor.
- **Una política** que propone órdenes.
- **Al conducir,** imagina 256 secuencias de 3 órdenes, 16 de ellas de la política, y ejecuta la primera de las mejores. Tarda unos 75 ms por decisión en un núcleo.
- **No tiene** modelo de bicicleta, ni filtro, ni las 80 políticas, ni geometría de choques. Todo lo aprende conduciendo en MuJoCo.

Es una versión pequeña del TD-MPC2 publicado (capas de 128 en vez de 512), porque en el CESGA el proyecto solo tiene torch para procesador.

**Cómo se entrena** (`entrenar.py`). En cada trabajo de 32 núcleos, 8 aprenden y 24 conducen a la vez en MuJoCo con el modelo del momento, en los escenarios de entrenamiento de siempre y con el terreno sorteado en cada episodio. Tres de los conductores empiezan dando demostraciones con políticas `E_pert` y luego pasan a planificar. Presupuesto fijado: 3 repeticiones de 5,3 horas (unos 5 millones de pasos cada una).

**Con qué se compara** (fijado antes de entrenar; `experiments/21_latente/README.md`). En el conjunto de desarrollo y con las condiciones de MuJoCo del experimento 20:

- **P1:** ¿supera al planificador con el modelo a mano (la octava ronda, con y sin su corrección)?
- **P2:** ¿aporta imaginar, o basta su política sola?
- **P3:** ¿aporta el modelo frente a una política PPO afinada en la misma física (`E_pert_mj`, que también se entrena ahora)?

**Ventajas que se le dan, a propósito.** Se entrena en MuJoCo (la octava no ha visto esa física), recibe los parámetros reales del vehículo (la octava los estima) y cuenta con demostraciones. Si aun así no llega, el resultado es firme; si supera, habrá que leerlo junto a la política PPO afinada.

**Cambios en el código.** El entorno puede sortear el nivel del terreno en cada episodio (`terreno_rango`), el examen acepta `--model latente:...`, y hay 4 pruebas automáticas nuevas (pasan las 135).

**Primera tanda: no ha aprendido a completar la maniobra.** Tras 5,3 horas, en su curva de entrenamiento completa el 9,2 %, el 8,6 % y el 10,5 % de las maniobras (las tres repeticiones, última hora). Choca menos que al principio (del 85 % al 20–45 %), pero casi todos los episodios acaban por tiempo agotado.

**Por qué, mirando el modelo por dentro** (una repetición, con sus propios datos de entrenamiento):

- **No predice el movimiento.** En 0,1 s el vehículo avanza 8 cm como mucho, y el modelo acierta lo mismo que decir "no cambia nada".
- **No prevé los finales.** A una llegada, que vale +100, le predice +3; a un choque, que vale −42, entre −1 y −3,5.
- **Cambia de sentido de marcha en el 19 % de los pasos** (las demostraciones, en el 2 %). Cada cambio cuesta 1 s parado: el vehículo pasa parado el 52 % del tiempo.

**Segunda tanda, la única que admitía el plan** (cambios escritos en el README antes de lanzarla y antes de examinar la primera):

1. **Decide cada 0,5 s en vez de cada 0,1 s.** Lo que imagina pasa de 0,3 s a 1,5 s y un cambio de marcha cabe dentro. Es el periodo con el que decide la octava.
2. **El modelo predice el cambio respecto al estado actual,** no el estado entero; arranca siendo "no cambia nada".
3. **Los choques y las llegadas pesan 5 veces más** al aprender la recompensa y el final del episodio.

La regla para lanzarla era acabar por debajo del 10 % de media. Se ha cumplido por poco (9,4 %). El presupuesto, las preguntas y los umbrales no cambian, y no habrá tercera tanda.

**La política PPO de control** (`E_pert_mj`) ha acabado: 70–73 % en sus escenarios de validación, que no son los del examen.

**Examen de la primera tanda** (conjunto de desarrollo, 537 maniobras posibles, las dos condiciones de MuJoCo con terreno juntas). Entre paréntesis, escenarios con choque:

| Modelo | Maniobras completadas |
|---|---|
| Modelo latente planificando (repetición mediana) | 4,5 % (17 %) |
| Su política sola, sin imaginar | 0,7 % (39 %) |
| Política PPO afinada en MuJoCo (`ppo_mj`) | 56,3 % (45 %) |
| Planificador clásico | 49,7 % (45 %) |
| `F_pert` (no ha visto MuJoCo) | 60,8 % (40 %) |
| Octava ronda sin su corrección | 87,0 % (8 %) |
| Octava ronda | 81,2 % (9 %) |

- **P1: no llega, y choca más.** Queda 77 puntos por debajo de la octava ronda y choca en el doble de escenarios.
- **P2: sí, imaginar aporta.** Planificando completa 3,3 puntos más que su política sola y choca en el 17 % en vez del 66 % (misma repetición). Su política sola casi siempre choca.
- **P3: "sí" según la regla escrita, pero no es una ventaja real.** La regla daba el "sí" si chocaba menos que la política PPO, y choca menos (17 % frente a 45 %). Pero completa 52 puntos menos: choca menos porque apenas avanza. La regla estaba mal pensada; se deja escrita como estaba y se avisa.
- **Las tres repeticiones no coinciden:** 9,0 %, 4,5 % y 0,7 %.
- **Un resultado de paso:** afinar `E_pert` en MuJoCo no la mejora. Queda 4,5 puntos por debajo de `F_pert`, que nunca ha visto esa física, y choca más.

**Lectura.** Un modelo latente estándar, pequeño y con 5 horas de entrenamiento, no aprende la maniobra aunque se entrene en la misma física del examen, con los parámetros reales del vehículo y con demostraciones. Como se le daban esas ventajas, es un resultado firme para este tamaño y este presupuesto. No dice nada de un TD-MPC2 de tamaño completo con tarjeta gráfica.

**Segunda tanda: ahora sí aprende, pero no alcanza al planificador con el modelo a mano.** En su curva de entrenamiento acaba en el 91–95 % (la primera, en el 9 %). En el examen de desarrollo, con las mismas condiciones de antes:

| Modelo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| Modelo latente planificando (repetición mediana) | 69,7 % | 21 % |
| Su política sola, sin imaginar | 72,7 % | 17 % |
| Política PPO afinada en MuJoCo | 56,3 % | 45 % |
| `F_pert` | 60,8 % | 40 % |
| Octava ronda sin su corrección | 87,0 % | 8 % |
| Octava ronda | 81,2 % | 9 % |

- **P1: no llega, y choca más.** Queda 11,5 puntos por debajo de la octava ronda y 17 por debajo de la octava sin corrección, y choca en el 21 % de los escenarios frente al 8–9 %. Solo en la condición más dura (terreno fuerte) la diferencia en maniobras con la octava no es clara, pero también ahí choca más. Como no supera, no se usa el examen de confirmación.
- **P2: no, imaginar al conducir no aporta.** Su política sola completa 2,6 puntos más y choca menos, en las tres repeticiones.
- **P3: sí.** Completa 13 puntos más que la política PPO afinada en la misma física y choca la mitad.
- **Las tres repeticiones coinciden** (67–71 %).

**Qué se aprende de esto:**

- **El problema de la primera tanda era decidir cada 0,1 s.** En ese tiempo el vehículo casi no se mueve y el modelo no tiene nada que aprender. Decidiendo cada 0,5 s, el mismo método pasa del 4,5 % al 70 % con el mismo presupuesto. Los tres cambios se hicieron juntos, así que no se sabe cuánto pesa cada uno.
- **Es el mejor modelo aprendido de principio a fin en esta física:** por encima de las dos políticas PPO y del planificador clásico, con la mitad de choques.
- **Aun con ventajas, no alcanza al modelo escrito a mano.** Se entrenó en la física del examen, con los parámetros reales y con demostraciones, y la octava ronda, que no ha visto MuJoCo, sigue 11–17 puntos por encima y choca menos de la mitad.
- **Lo que le sirve del modelo del mundo es entrenar con él, no planificar con él.**
- **Del entrenamiento al examen pierde 23 puntos** (del 93 % al 70 %). Mirado después (ver abajo): es por los viñedos que no se parecen a los de entrenamiento.

**De dónde sale esa caída** (análisis hecho después de ver el resultado; explica, no confirma). El conjunto de desarrollo mezcla escenarios parecidos a los de entrenamiento con otros a propósito distintos. Por separado:

| Tipo de escenario | Modelo latente | Octava ronda | Octava sin corrección |
|---|---|---|---|
| Parecidos a los de entrenamiento (240) | 90 % (8 % choques) | 80 % (10 %) | 86 % (8 %) |
| Viñedos no vistos (238) | 59 % (19 %) | 94 % (4 %) | 98 % (2 %) |
| Vehículos no vistos (224) | 70 % (20 %) | 70 % (10 %) | 81 % (7 %) |
| Viñedos y vehículos no vistos (236) | 54 % (22 %) | 89 % (5 %) | 93 % (4 %) |

- **El examen mide bien:** en los escenarios parecidos a los de entrenamiento completa el 90 %, lo mismo que su curva.
- **Lo que falla es generalizar a viñedos nuevos.** Ahí pierde 35–39 puntos frente a la octava y choca cinco veces más. Con vehículos nuevos aguanta mejor.
- **En lo que conoce, supera a la octava ronda** (+9,6 puntos, sin chocar más) y empata con la octava sin corrección.
- **Por qué tiene sentido:** el modelo a mano comprueba los choques con geometría, que vale para cualquier viñedo. El modelo latente tiene que haber visto viñedos parecidos para saber dónde se choca.

**Estado:** experimento 21 cerrado; no habrá tercera tanda. La octava ronda sigue siendo el mejor modelo. Pasan las 137 pruebas automáticas (6 son del modelo latente).


### 1 de diciembre: el CESGA sí permite usar tarjeta gráfica

**Qué se ha comprobado.** El modelo latente del experimento 21 era pequeño porque el proyecto tenía instalado torch solo para procesador, no porque el CESGA no tenga tarjetas gráficas. Con el visto bueno previo, se ha hecho una prueba de acceso:

- **La cuenta puede pedir una A100** (40 GB) en la cola corta: dos trabajos de prueba, de 3 segundos y de 1 minuto, han corrido sin problema.
- **Hay un entorno aparte con torch para tarjeta gráfica** (`.venv_gpu`, 5,3 GB, dentro de la carpeta del proyecto). El entorno de siempre no se ha tocado.
- **Velocidad en una prueba sintética** (una red del tamaño de las del modelo latente): con capas de 128, 144 actualizaciones por segundo en 8 núcleos y 331 en la A100; con capas de 512, las del TD-MPC2 publicado, 70 y 339. Es decir, la red grande iría casi 5 veces más rápido que en procesador.

**Qué no se sabe.** Si ese uso tiene un coste o un cupo para el grupo: en la contabilidad del trabajo de prueba la tarjeta no sumó unidades, pero las condiciones de la cuenta las conoce quien la gestiona.

**El entrenamiento del modelo latente ya puede usar la tarjeta gráfica** (pedido el mismo día).

- **Qué cambia:** dos opciones nuevas en `entrenar.py`. Una pone en la tarjeta gráfica la parte que aprende; la otra fija el tamaño de la red (hasta el del TD-MPC2 publicado, 4 veces más ancho). Los 30 procesos que conducen siguen en procesador. Sin esas opciones todo corre como antes.
- **Probado:** 9 minutos en una A100 con la red de tamaño completo, de principio a fin. Pasan las 7 pruebas automáticas del modelo latente (una nueva).
- **Qué se ha visto en la prueba:** la parte que aprende va a 45 actualizaciones por segundo (29 en procesador con la red pequeña). Pero conducir planificando con la red grande es 3–4 veces más lento por decisión, así que en las mismas 5,3 horas se recogería un tercio de los datos. El límite pasa a ser conducir, no aprender.
- **Por qué la parte que aprende no va más rápido:** la limita el procesador, no la tarjeta. Cada actualización son unas 600 operaciones pequeñas que lanza Python una a una; la A100 solo trabaja un tercio del tiempo. El techo con este código es de unas 79 actualizaciones por segundo, no las 340 de la prueba sintética, que no era comparable. Con dos ajustes que no cambian los cálculos se gana un 9 %. Ir más allá pediría compilar la actualización o usar lotes mayores, y no compensa mientras el límite sea conducir.

**Qué no se ha hecho.** No se ha lanzado ningún entrenamiento completo con tarjeta gráfica. Antes hay que fijar la pregunta y la regla en el README y saber si ese uso tiene coste o cupo.

### 1 de diciembre: el modelo latente a tamaño completo (experimento 22, terminado)

**Qué se ha pedido.** Lanzar el entrenamiento completo del modelo latente con tarjeta gráfica.

**Por qué es un experimento nuevo.** El experimento 21 se cerró diciendo que no habría tercera tanda. Para no saltarse esa regla, esto va aparte, con su pregunta y sus reglas escritas antes de lanzar (`experiments/22_latente_grande/README.md`).

**Qué cambia respecto a la segunda tanda del experimento 21.** Solo dos cosas: la red es 4 veces más ancha (el tamaño del TD-MPC2 publicado) y la parte que aprende va en una A100. Todo lo demás es igual.

**Lo que se sabe de antemano.** Conducir planificando con la red grande es 3–4 veces más lento, así que en las mismas 5,3 horas habrá alrededor de un tercio de los datos. Se compara a igual tiempo, no a igual cantidad de datos.

**Preguntas fijadas** (conjunto de desarrollo, mismos umbrales de siempre):

- **P1:** ¿aporta el tamaño? El modelo grande frente al pequeño (72,7 %).
- **P2:** ¿alcanza al planificador con el modelo a mano (81–87 %)?
- **P3:** ¿aporta ahora imaginar al conducir? En el experimento 21 no aportaba.
- Además se dará el desglose por tipo de escenario, porque el fallo del modelo pequeño estaba en los viñedos no vistos.

**Resultado: el modelo grande no mejora al pequeño.** Las 3 repeticiones acabaron bien (5,3 horas cada una, con una A100).

| Modelo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| Modelo latente grande, solo su política | 68,8 % | 19,6 % |
| Modelo latente grande, imaginando al conducir | 62,3 % | 27,4 % |
| Modelo latente pequeño (experimento 21), solo su política | 72,7 % | 16,8 % |
| Planificador con el modelo a mano (octava ronda) | 81–87 % | 8–9 % |

- **P1, ¿aporta el tamaño? No:** queda 3,9 puntos por debajo del pequeño y choca algo más. La diferencia se distingue del azar.
- **P2, ¿alcanza al planificador con el modelo a mano? No:** queda 12–18 puntos por debajo y choca el doble.
- **P3, ¿aporta imaginar al conducir? No:** imaginando completa 6,5 puntos menos que su política sola y choca más.

**Dónde falla.** Igual que el pequeño: en viñedos como los de entrenamiento completa el 93 % (más que el planificador con el modelo a mano, 80–86 %), pero en viñedos que no ha visto baja al 46 % y choca en el 41 % de los escenarios (el planificador: 94–98 %). El modelo grande pierde frente al pequeño justo ahí.

**Por qué.** Como se sabía de antemano, conducir con la red grande es más lento: en el mismo tiempo ha recogido el 28 % de los datos. Eso pesa más que tener una red mayor. Lectura hecha después de ver el resultado: el límite de este tipo de modelo no es su tamaño, sino la variedad de viñedos con la que se entrena.

**Sobre alargar el entrenamiento.** La regla escrita ("si la última hora supera a la anterior en más de 3 puntos") admite dos formas de medir y no dan lo mismo: +2,0 puntos (no se alarga) o +3,3 (se alarga). La diferencia entre ambas es ruido. No se ha alargado; queda por decidir. Serían otras 16 horas de A100.

**Qué es exactamente lo que no generaliza (mirado después, a preguntas del usuario).** Los viñedos "no vistos" del examen se salen de lo entrenado en tres cosas posibles: calle más ancha, cabecera más ancha o saltar más calles (5–6; en entrenamiento, 4 como mucho). Separándolos:

| Qué es nuevo | Modelo latente grande | Modelo latente pequeño | Planificador con el modelo a mano |
|---|---|---|---|
| Solo la calle, más ancha | 93 % | 98 % | 95 % |
| Solo la cabecera, más ancha | 91 % | 100 % | 100 % |
| Saltar 5–6 calles | 3 % (choca en el 76 %) | 18 % (53 %) | 98 % (2 %) |

- **El fallo es uno solo: saltar más calles de las que ha practicado.** Con calles o cabeceras distintas el modelo latente sí generaliza.
- **Por qué:** el modelo no ve el viñedo, solo recibe 19 números. Si la meta está más lejos que en cualquier maniobra de entrenamiento, esos números toman valores que nunca ha visto, y el número de calles le llega recortado al máximo conocido. El planificador imagina con la geometría real y no necesita haberlo visto antes.
- **Consecuencia:** es un fallo de cobertura del entrenamiento, no del tipo de modelo. Entrenar con saltos de hasta 6 calles debería cerrarlo; no está probado.

Sigue sin saberse si el uso de la tarjeta gráfica tiene coste o cupo para el grupo. `eval_set_v3` sigue sin usarse con MuJoCo.

### 1 de diciembre: el modelo latente entrenado también con saltos de 5 y 6 calles (experimento 23, confirmado)

**Qué se ha pedido.** Comprobar si el fallo del modelo latente se cierra con solo practicar saltos de más calles.

**Qué se hace.** Se entrena el modelo pequeño del experimento 21 exactamente igual, con una sola diferencia: los escenarios de entrenamiento saltan de 1 a 6 calles en lugar de 1 a 4. No cambia el modelo, ni lo que recibe, ni el examen.

**Preguntas fijadas antes de lanzar** (`experiments/23_latente_calles/README.md`):

- **P1, ¿se cierra el fallo?** En los escenarios de 5–6 calles, frente al modelo anterior (15,7 %) y frente al planificador con el modelo a mano (90–95 %).
- **P2, ¿a costa de lo demás?** En el resto de escenarios, donde el modelo anterior completa el 88,8 % (el planificador, 79–85 %).
- **P3, ¿y en conjunto?** Frente al modelo anterior (72,7 %) y al planificador (81–87 %).

**Cautelas.** La idea salió de mirar el mismo conjunto con el que se va a medir. Y si funciona, dirá que al modelo le faltaba práctica, no que sepa hacer lo que no ha practicado.

**Resultado (2 de diciembre): el fallo se cierra, y el modelo latente supera a la octava ronda en el conjunto de desarrollo.** Los tres pasos (generar escenarios, entrenar 3 repeticiones de 5,3 horas en procesador y examinar) acabaron bien.

| Modelo | Todo | Saltos de 5–6 calles | Resto |
|---|---|---|---|
| Modelo latente nuevo (su política sola) | 89,1 % (choca en el 6,2 %) | 97,9 % (0,4 %) | 86,6 % (7,7 %) |
| Modelo latente anterior | 72,7 % (16,8 %) | 15,7 % (50,8 %) | 88,8 % (8,4 %) |
| Octava ronda (el mejor modelo del proyecto) | 81,2 % (8,6 %) | 89,8 % (4,7 %) | 78,8 % (9,5 %) |
| Octava ronda sin la corrección aprendida | 87,0 % (7,9 %) | 94,5 % (3,0 %) | 84,8 % (9,1 %) |

- **P1, ¿se cierra el fallo? Sí.** En saltos de 5–6 calles pasa del 15,7 % al 97,9 %, y de chocar en la mitad de los escenarios a no chocar casi nunca.
- **P2, ¿a costa de lo demás? Un poco.** En el resto pierde 2,1 puntos (justo distinguible del azar), sin chocar más. Era el coste previsto de repartir la práctica.
- **P3, en conjunto:** supera al modelo anterior por 16,4 puntos y **a la octava ronda por 7,9 puntos, chocando menos**. Con la octava ronda sin la corrección aprendida queda 2,1 puntos por encima, que no se distingue del azar: empate.
- Imaginar al conducir sigue sin aportar: la política sola completa 3,7 puntos más que imaginando.

**Qué significa.** Es la primera vez que un modelo aprendido de principio a fin iguala o supera al planificador con el modelo escrito a mano en la otra física. El fallo de los experimentos 21 y 22 no era del tipo de modelo ni de su tamaño: le faltaba practicar una cosa.

**Qué no significa.**

- No es una comparación entre iguales: el modelo latente se entrena en MuJoCo y recibe los datos reales del vehículo y del viñedo; la octava ronda no ha visto MuJoCo y estima el vehículo mientras conduce.
- La idea salió de mirar el mismo conjunto con el que se ha medido, y saltar 5–6 calles ya no es algo "no visto" para el modelo.
- No cambia por sí solo el "mejor modelo" del proyecto: la octava ronda se adoptó con un criterio de seguridad en el simulador propio, que aquí no se ha medido.

**Confirmación en un examen sin usar: se confirma.** Como estaba fijado, se examinó una sola vez en `eval_set_v3` (1 200 escenarios, sin usar hasta ahora con esta física), con el modelo y la comparación escritos antes de lanzarlo.

| Modelo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| Modelo latente nuevo | 87,1 % | 5,9 % |
| Octava ronda | 81,0 % | 9,0 % |
| Octava ronda sin la corrección aprendida | 85,3 % | 8,2 % |
| Modelo latente anterior | 70,2 % | 17,5 % |

- **Frente a la octava ronda, que era la comparación que decidía:** 6,1 puntos más y menos choques, las dos cosas bien distinguibles del azar. En desarrollo eran 7,9 puntos.
- **Frente a la octava ronda sin la corrección aprendida:** 1,8 puntos más y menos choques. Aquí la ventaja es pequeña y depende de la repetición: las otras dos repeticiones del modelo completan el 83,9 % y el 88,1 %.
- **El fallo sigue cerrado:** en saltos de 5–6 calles, 93 % (el anterior, 17 %).
- **Donde menos ventaja tiene** es con vehículos que no ha visto (78 %, entre el 75 % y el 81 % de las dos versiones del planificador).

Las cautelas de arriba siguen valiendo: no es una comparación entre iguales y no cambia por sí solo el mejor modelo del proyecto. Queda por medir lo que haría falta para eso: el modelo latente sin recibir los datos reales del vehículo, y en el simulador propio con el criterio de seguridad.

### 2 de diciembre: el modelo latente sin los datos reales del vehículo (experimento 24, terminado)

**Qué se ha pedido.** Medir el modelo latente del experimento 23 sin darle los datos reales del vehículo, estimándolos aparte.

**Qué se hace.** No se entrena nada. El modelo recibe 19 números; 4 de ellos describen el vehículo (distancia entre ejes, giro máximo y dos retardos). En lugar de los reales, se le dan los que estima mientras conduce el filtro de la octava ronda, sin tocar sus ajustes. Los 3 números del viñedo siguen siendo los reales, porque en el vehículo salen del mapa.

**Qué queda registrado.** En cada escenario se guarda el error de la estimación, parámetro a parámetro, además de si la maniobra se completa.

**Preguntas fijadas antes de lanzar** (`experiments/24_latente_estimado/README.md`):

- **P1:** ¿cuánto cuesta no conocer el vehículo? Frente al mismo modelo con los datos reales (89,1 %).
- **P2:** ¿sigue por delante de la octava ronda (81,2 %)? Aquí ya ninguno de los dos recibe el vehículo real.
- **P3:** ¿sirve estimar, o da igual no saber nada? Frente al mismo modelo con valores medios fijos.

**Cautelas.** El modelo nunca se entrenó con datos equivocados: si pierde mucho, el arreglo sería entrenarlo con la estimación, que es otro experimento. Y en esta física el filtro compensa con sus parámetros efectos que su modelo simple no tiene, así que su "error" no es limpio.

**De paso, una pregunta del usuario: ¿la dinámica cambia dentro de un mismo episodio?** No. En todas las versiones el vehículo, sus efectos no modelados y el terreno se sortean al empezar cada maniobra y se mantienen fijos hasta el final. Lo que sí varía durante la maniobra es cómo se notan (la pendiente empuja distinto según hacia dónde mire el vehículo; el deslizamiento depende de la velocidad), pero los valores no cambian. Un cambio a mitad de maniobra, como pasar de tierra firme a barro, no está ni en el entrenamiento ni en los exámenes.

**Resultado: sin los datos reales del vehículo, el modelo latente pierde 15 puntos y vuelve a quedar por debajo de la octava ronda.**

| De dónde salen los datos del vehículo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| Los reales (experimento 23) | 89,1 % | 6,2 % |
| Estimados mientras conduce | 74,3 % | 18,2 % |
| Valores medios fijos (no sabe nada) | 62,2 % | 20,9 % |
| Octava ronda, que también los estima | 81,2 % | 8,6 % |

- **P1, ¿cuánto cuesta no conocer el vehículo?** 14,8 puntos, y choca el triple.
- **P2, ¿sigue por delante de la octava ronda?** No: queda 6,9 puntos por debajo y choca el doble. En ninguna de las tres repeticiones la alcanza.
- **P3, ¿sirve estimar?** Sí: 12,1 puntos mejor que no saber nada.

**El error de la estimación, que era lo que se quería poder medir.** En una escala donde 0 es acertar y 1 es equivocarse en todo el rango posible, el filtro falla 0,10 de media. Casi todo el fallo está en la distancia entre ejes (0,21); el giro máximo y los retardos salen bien (0,03–0,06). Y ese error explica la pérdida: en el tercio de escenarios donde menos se equivoca, el modelo completa el 92,5 %, casi lo mismo que con los datos reales; en el tercio donde más, el 53,6 %.

**Por qué a la octava ronda le afecta menos el mismo error.** Usa el mismo filtro y se equivoca igual, pero imagina la maniobra con varios vehículos posibles y elige con margen. El modelo latente recibe un solo valor y se lo cree.

**Algo que no se esperaba.** Cuando hay ruido en los sensores, el modelo casi no pierde: 89,8 % frente a 91,2 % con los datos reales, y pasa en las tres repeticiones. La explicación probable, sin comprobar: en ese caso al filtro se le dice que admita más discrepancia, y eso le viene bien en esta física, donde su modelo simple no encaja del todo. Sin ese margen achaca las diferencias a la distancia entre ejes. Es una pista para un arreglo barato, pero se ha visto después de medir, así que pide un experimento aparte con un examen nuevo.

**Qué significa.** El resultado del experimento 23 dependía de conocer el vehículo exacto. Para el Twizy, donde no se conoce, la octava ronda sigue siendo mejor. La vía no está cerrada: quedan dos arreglos sin probar, entrenar el modelo recibiendo la estimación en vez del valor real, y el margen del filtro.

### 2 de diciembre: el modelo latente entrenado con el vehículo estimado (experimento 25, terminado)

**Qué se ha pedido.** Entrenar el modelo latente recibiendo la estimación del vehículo en vez del valor real.

**Por qué.** En el experimento 24 el modelo perdió 15 puntos al recibir el vehículo estimado, porque nunca se había entrenado con datos equivocados. La idea es que, si desde el principio ve lo mismo que verá después, aprenda a convivir con ese error.

**Qué se hace.** El mismo entrenamiento del experimento 23, con una sola diferencia: mientras conduce para aprender, cada conductor lleva el filtro de la octava ronda y el modelo recibe lo que ese filtro estima. El filtro no se toca.

**Lo que se sabe de antemano.** El filtro cuesta tiempo en cada decisión, así que en las mismas 5,3 horas se recogerán menos datos (en una prueba corta en local, menos de la mitad). Se compara a igual tiempo.

**Preguntas fijadas antes de lanzar** (`experiments/25_latente_entrenado_estimado/README.md`):

- **P1:** ¿se arregla entrenando con la estimación? Frente al modelo del experimento 24 (74,3 %).
- **P2:** ¿alcanza a la octava ronda (81,2 %)? Si la supera, se confirma en un examen nuevo.
- **P3:** ¿cuánto queda hasta conocer el vehículo real (89,1 %)?

**Resultado en desarrollo: entrenar con la estimación recupera casi todo lo perdido.** Las 3 repeticiones acabaron bien; recogieron el 66 % de los datos del experimento 23, más de lo previsto.

| Modelo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| Entrenado con la estimación, sin conocer el vehículo | 86,4 % | 10,8 % |
| Entrenado con el real, recibiendo la estimación (experimento 24) | 74,3 % | 18,2 % |
| El que recibe el vehículo real (experimento 23) | 89,1 % | 6,2 % |
| Octava ronda | 81,2 % | 8,6 % |
| Octava ronda sin la corrección aprendida | 87,0 % | 7,9 % |

- **P1, ¿se arregla entrenando con la estimación? Sí:** 12,1 puntos más y muchos menos choques.
- **P2, ¿alcanza a la octava ronda?** Completa 5,2 puntos más, bien distinguibles del azar. En choques queda algo por encima (10,8 % frente a 8,6 %), justo sin llegar a distinguirse del azar. Con el criterio escrito cuenta como "supera", pero por los choques es un resultado ajustado. Con la octava ronda sin la corrección aprendida empata en maniobras y choca más.
- **P3, ¿cuánto queda hasta conocer el vehículo?** 2,7 puntos y 4,6 de choques.

**El filtro se equivoca igual que antes; lo que ha cambiado es que el modelo ya no se lo cree a ciegas.** En los escenarios donde el filtro más falla, el modelo anterior completaba el 54 %; este, el 81 %.

**Dónde gana y dónde no.** La ventaja sobre la octava ronda sale del terreno difícil (84,5 % frente a 73,6 %). En terreno firme o normal van a la par, y ahí el modelo latente choca más (9 % frente a 4–5 %).

**Cautela nueva: las tres repeticiones no coinciden** (82,5 %, 86,4 % y 90,1 %). La peor empata con la octava ronda y choca el doble. El resultado depende de la repetición más que en el experimento 23.

**Confirmación en un examen nuevo: no se confirma.** Se generó `eval_set_v6` (1 200 escenarios) y se examinó una sola vez, con el modelo y la comparación escritos antes.

| Modelo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| Modelo latente entrenado con la estimación | 85,4 % | 13,2 % |
| Octava ronda | 83,8 % | 8,2 % |
| Octava ronda sin la corrección aprendida | 87,8 % | 7,7 % |
| Modelo latente del experimento 24 | 73,1 % | 17,6 % |

- **Frente a la octava ronda:** completa 1,6 puntos más, que no se distinguen del azar, y choca claramente más. Es un empate en maniobras con peor seguridad, no una mejora.
- **Lo que sí se sostiene:** la mejora de 12 puntos sobre el experimento 24. Entrenar con la estimación funciona.
- **Por qué cambia respecto al conjunto de desarrollo:** el modelo latente saca casi lo mismo (85,4 % frente a 86,4 %); es la octava ronda la que sale mejor en este examen (83,8 % frente a 81,2 %). La ventaja de desarrollo era en parte suerte del conjunto.
- **Las tres repeticiones siguen sin coincidir** (81,4 %, 85,4 % y 91,0 %), y en ninguna choca menos que la octava ronda.
- **Por terreno:** en el de campo pierde frente a la octava ronda (87 % frente a 91 %); en el difícil gana (84 % frente a 76 %).

**Conclusión.** Sin conocer el vehículo, el modelo latente ya está a la altura de la octava ronda en maniobras completadas, pero choca más. La octava ronda sigue siendo el mejor modelo. Lo que queda por resolver en esta vía son los choques y la diferencia entre repeticiones, no las maniobras.

### 2–3 de diciembre: las políticas latentes dentro del planificador (experimento 26)

**Qué se ha pedido.** Mejorar más el modelo latente, que ya completa tantas maniobras como la octava ronda sin conocer el vehículo pero choca más y depende de la repetición.

**Qué se prueba.** Dos ideas que no requieren entrenar, con los modelos del experimento 25:

- **Dar margen al filtro.** Que admita más discrepancia entre lo que ve y lo que predice. En el experimento 24 pareció reducir su error.
- **Meter las políticas latentes dentro del planificador de la octava ronda.** El planificador ya elige en cada momento entre 80 políticas imaginando cómo acabaría cada una; ahora tiene además las 3 latentes. Así él descarta la que imagina chocando, y dispone de las tres repeticiones en vez de depender de una. Se prueba sobre la octava ronda y sobre su versión sin la corrección aprendida.

**Por qué puede no funcionar.** El simulador interno del planificador no tiene la física de MuJoCo: si no distingue cuándo una política latente va mejor, no la elegirá.

**Reglas fijadas antes de lanzar** (`experiments/26_hibrido_latente/README.md`). Para ser candidato a mejor modelo en esta física hay que superar a la octava ronda en maniobras, no chocar más que ella (ni siquiera sin distinguirse del azar, más estricto que antes) y no quedar por debajo de su versión sin la corrección aprendida. Si hay candidato, se confirma una vez en un examen nuevo.

**Resultado en el conjunto de desarrollo (3 de diciembre).** Maniobras posibles completadas y escenarios con choque, en la otra física (MuJoCo):

| Modelo | Completa | Choca |
|---|---|---|
| Octava ronda | 81,2 % | 8,6 % |
| Octava ronda sin la corrección aprendida | 87,0 % | 7,9 % |
| Modelo latente solo (experimento 25) | 86,4 % | 10,8 % |
| Modelo latente solo, con margen en el filtro | 85,3 % | 11,9 % |
| Octava ronda + políticas latentes | 86,1 % | 10,6 % |
| Octava ronda sin corrección + políticas latentes | 91,3 % | 8,3 % |

- **Dar margen al filtro no aporta.** El filtro se equivoca menos con la distancia entre ejes, pero el modelo no conduce mejor.
- **Las políticas latentes dentro del planificador suman 4–5 puntos** a las dos versiones de la octava ronda. Sobre la versión sin corrección lo hacen sin chocar más, y esa combinación cumplía las tres reglas: era el candidato.
- **El planificador las usa solo cuando le hacen falta:** en la mitad de las maniobras no las elige nunca; de media conducen el 27 % del tiempo. Cada decisión tarda un 10 % más.

**Confirmación en un examen nuevo (`eval_set_v7`, 1 200 escenarios): no confirmado, por los choques.**

| Modelo | Completa | Choca |
|---|---|---|
| Octava ronda | 82,9 % | 8,1 % |
| Octava ronda sin la corrección aprendida | 86,0 % | 9,0 % |
| Octava ronda sin corrección + políticas latentes | 90,6 % | 9,8 % |

- **Las maniobras se confirman:** 7,7 puntos más que la octava ronda, muy lejos del azar.
- **Los choques no:** 9,8 % frente a 8,1 %. La regla escrita pedía no chocar más, así que no se confirma.
- **De dónde sale la diferencia.** En el conjunto de desarrollo la versión sin corrección chocaba algo menos que la octava ronda; en el examen, algo más. Las políticas latentes añaden menos de un punto en los dos. El exceso se concentra en los escenarios al límite de lo posible: ahí la combinación completa el 76 % (la octava ronda, el 58 %) pero choca en el 28 % (18 %).
- **Frente a la versión sin corrección, la ventaja es la misma en los dos conjuntos:** +4,4 y +4,6 puntos, sin que se distingan más choques.

**Conclusión.** La octava ronda sigue siendo el mejor modelo. Queda un resultado sólido: por primera vez, algo aprendido como modelo del mundo mejora al modelo escrito a mano cuando se le deja competir dentro del planificador, y lo hace en dos conjuntos distintos. Lo que le impide ser adoptado son los choques en los escenarios al límite, donde el simulador interno del planificador no ve venir el choque de la política latente.

### 3 de diciembre: que decida el modelo del mundo (experimento 27)

**Qué se ha pedido.** En el experimento 26, quien imaginaba la maniobra era el simulador escrito a mano de la octava ronda; del modelo del mundo solo se usaba su política. Se pide que la solución sea un modelo del mundo de verdad.

**Qué se prueba.** Los tres modelos latentes del experimento 25, juntos y sin entrenar nada. Cada medio segundo, cada uno propone una orden; los tres puntúan las tres propuestas imaginando con lo que aprendieron (cómo se mueve el vehículo, qué recompensa da y si la maniobra acaba), y se ejecuta la mejor. El simulador a mano no interviene. Seis variantes: imaginando 0, 1,5 o 5 segundos, y juntando las notas con la media o con la del modelo más pesimista.

**Por qué puede funcionar.** Entre los tres modelos, alguno completa el 95 % de las maniobras posibles, y solo en el 3,8 % de los escenarios chocan los tres.

**Por qué puede no funcionar.** Hasta ahora imaginar en el latente nunca mejoró a la política sola, y los modelos no han visto maniobras imposibles: ahí intentan la maniobra y chocan en el 32–60 % de los casos (la octava ronda, en el 6 %).

**Reglas fijadas antes de lanzar** (`experiments/27_conjunto_mundo/README.md`). Las mismas condiciones del experimento 26 para ser candidato, y confirmación en un examen nuevo. Si falla por choques, está prevista una segunda tanda: que el propio modelo del mundo decida no intentar la maniobra cuando prevé que acabará mal.

**Primera tanda (conjunto de desarrollo).** Maniobras posibles completadas y escenarios con choque, en la otra física (MuJoCo):

| Modelo | Completa | Choca | Choca en maniobras imposibles | Tiempo por decisión |
|---|---|---|---|---|
| Octava ronda | 81,2 % | 8,6 % | 6,3 % | 210 ms |
| Un modelo latente solo (el mediano) | 86,4 % | 10,8 % | 32,5 % | |
| Los tres juntos, sin imaginar | 90,0 % | 10,9 % | 41,3 % | 39 ms |
| Los tres juntos, imaginando 1,5 s | 92,3 % | 9,4 % | 36,5 % | 47 ms |
| Los tres juntos, imaginando 5 s | 93,1 % | 8,9 % | 38,9 % | 57 ms |

- **Juntar los modelos aporta** (6,7 puntos más que uno solo) **e imaginar también** (2–3 puntos más que usar solo el valor aprendido, y menos choques). Es la primera vez que imaginar con el modelo aprendido mejora algo en esta línea.
- **Se quedó a 0,3 puntos de la condición de choques,** por las maniobras imposibles: las intenta y choca en 4 de cada 10. En las posibles choca menos que nadie (5,4 %).

**Segunda tanda: que el modelo decida cuándo no intentarlo.** La nota que los modelos dan a su primera orden distingue bastante bien las maniobras imposibles. Regla nueva: si esa nota es mala, el vehículo no arranca; si se hunde a mitad de maniobra, frena y se queda parado. De cinco combinaciones de umbrales, la elegida con la regla escrita antes (la que más completa chocando como mucho en el 6,6 %) completa el 91,8 % y choca en el 6,1 %. Deja sin arrancar el 22 % de las maniobras imposibles y menos del 1 % de las posibles.

**Confirmación en un examen nuevo (`eval_set_v8`, 1 200 escenarios): confirmado.**

| Modelo | Completa | Choca | Tiempo por decisión |
|---|---|---|---|
| Octava ronda | 82,1 % | 8,9 % | 206 ms |
| Octava ronda sin la corrección aprendida | 85,7 % | 9,0 % | 143 ms |
| Conjunto de modelos del mundo, con la regla | 89,3 % | 6,8 % | 54 ms |

- **Completa 7,3 puntos más que la octava ronda y choca menos,** las dos diferencias lejos del azar.
- **Casi toda la ventaja está en el terreno difícil** (86 % frente a 73 %). En el terreno normal van casi a la par (92,5 % frente a 90,8 %).
- **Donde más gana es en los escenarios al límite de lo posible** (86 % frente a 62 %, con menos choques).
- **Donde no gana:** con viñedo y vehículo no vistos a la vez empata y choca algo más; y en las maniobras imposibles sigue chocando más (21 % frente a 12 %).

**Conclusión.** Es el primer modelo aprendido de principio a fin que supera a la octava ronda en un examen nuevo, en maniobras y en choques a la vez, y decide en la cuarta parte del tiempo. Quien imagina y elige es el modelo del mundo. Tres cautelas: (1) está entrenado y medido solo en la otra física, y la octava ronda no la ha visto, así que no compiten en igualdad; (2) no se ha medido en el simulador propio, donde se fijó el criterio de seguridad con el que se adoptó la octava ronda, que por eso sigue siendo el mejor modelo adoptado; (3) el filtro que estima el vehículo sigue siendo el de la octava ronda, escrito a mano. Lo siguiente sería entrenar los modelos viendo maniobras imposibles, que ahora no han visto, y medirlo en el simulador propio.

### 4–7 de diciembre: entrenar viendo maniobras imposibles (experimento 28)

**Qué se ha pedido.** Entrenar los modelos del mundo viendo maniobras imposibles, que es donde el modelo del experimento 27 todavía choca (en una de cada cinco).

**Por qué chocan ahí.** Casi todas las maniobras imposibles del examen salen de una esquina de los rangos de entrenamiento: cabecera estrecha, vehículo largo y poco giro. Al entrenar, esa esquina aparece en el 2 % de los escenarios, y además los imposibles se descartaban porque no tienen camino guía. Los modelos nunca vieron uno.

**Qué se cambia.** Solo la biblioteca de escenarios de entrenamiento: a los 1 963 de siempre se añaden 1 000 de esa esquina, incluidos los imposibles (se espera que sean el 17 % de los episodios). En ellos no hay camino guía ni premio por avanzar; quedarse parado cuesta menos que chocar. La recompensa no se toca.

**Cautela.** El modelo nuevo practica justo el tipo de escenario difícil que sale en el examen (con escenarios distintos), y los modelos con los que se compara no lo hicieron. Mide si practicar ayuda, no una comparación entre iguales.

**Reglas fijadas antes de lanzar** (`experiments/28_latente_imposibles/README.md`). Mejora al modelo del experimento 27 si choca menos sin completar menos maniobras; en ese caso se confirma una vez en un examen nuevo.

**Resultado (7 dic.).** Practicar con maniobras imposibles sirve para lo que se buscaba: los modelos las reconocen mejor y, con la regla de no arrancar recalculada para ellos, chocan solo en el 7 % de los escenarios imposibles (el modelo del experimento 27, en el 22 %; la octava ronda, en el 6 %). **Pero completan menos maniobras posibles** (88,9 % frente a 91,8 %) y en total chocan lo mismo (5,6 % frente a 6,1 %). Con imposibles en la biblioteca practican menos las posibles en las mismas horas: lo ganado en un lado se pierde en el otro.

**Decisión:** ninguna variante mejora al modelo del experimento 27, así que no hay candidato y no se gasta el examen nuevo. El mejor modelo del mundo en MuJoCo sigue siendo el del experimento 27; el adoptado, la octava ronda.

### 7–8 de diciembre: un modelo del mundo con memoria, sin el filtro escrito a mano (experimento 29)

**Qué se ha pedido.** Un análisis de por dónde seguir para que la solución sea más robusta y dependa menos de piezas escritas a mano, y preparar la primera vía.

**Qué queda escrito a mano en el modelo del mundo.** Los 4 datos del vehículo (los da un filtro que usa las ecuaciones de la bicicleta), el viñedo como 3 números, la recompensa que sigue un camino de un planificador clásico y los umbrales de parar. La que más pesa es la primera: con los datos reales del vehículo el modelo completa el 86–89 % de las maniobras; con el filtro, el 86 % (semilla mediana); sin nada, el 62 %.

**Por qué depende del filtro.** El modelo no tiene memoria: cada decisión mira un solo instante, así que no puede deducir el vehículo de cómo ha ido respondiendo.

**Qué se prueba.** Se le tapan los 4 datos del vehículo y a cambio ve lo que hizo el vehículo en sus últimas 32 decisiones (16 s): cuánto avanzó, giró y aceleró con cada orden. Una red pequeña lo resume. Tres variantes: memoria sin ninguna etiqueta, memoria con una ayuda al entrenar (aprende también a decir qué vehículo es) y un control sin memoria ni datos del vehículo.

**Reglas fijadas antes de lanzar** (`experiments/29_latente_memoria/README.md`). La memoria sustituye al filtro si no completa menos maniobras (margen de 2 puntos) ni choca más. Si los tres modelos juntos lo consiguen, se confirma una vez en un examen nuevo.

**Resultado en el conjunto de desarrollo (8 dic.).** La memoria hace lo que se buscaba en los terrenos sin ruido de sensores:
- **Sustituye al filtro escrito a mano:** completa el 89,1 % de las maniobras frente al 86,4 % y no choca más (9,1 % frente a 10,8 %).
- **La usa de verdad:** el control sin memoria ni datos del vehículo se queda en el 81,7 % y choca más.
- **Los tres modelos juntos, con la regla de parar,** igualan al mejor modelo del experimento 27 (91,4 % y 5,0 % de choques, frente a 91,8 % y 6,1 %) sin usar el filtro.

**El punto débil: el ruido de sensores.** Con ruido en los sensores la memoria pierde unos 10 puntos y choca el doble, y con la regla de parar abandona la mitad de las maniobras (49 %). Los modelos con filtro no lo notan (93 %). Lo más probable es que sea porque la memoria se entrenó sin ruido. Un vehículo real tiene ruido de sensores, así que este modelo no se puede adoptar tal cual: hay que entrenarlo con ruido.

**Confirmado en un examen nuevo (8 dic.).** En 1 200 escenarios que ningún modelo había visto, los tres modelos con memoria completan el 90,8 % de las maniobras y chocan en el 5,1 %; el mejor modelo del experimento 27, que usa el filtro, el 91,1 % y el 6,1 %; la octava ronda, el 84,2 % y el 7,9 %. La regla fijada se cumple: la memoria sustituye al filtro.

**Decisión:** el modelo adoptado no cambia. Falta entrenar la memoria con ruido de sensores, que es donde falla, y sigue medido solo en MuJoCo. El entrenamiento que se perdió por la caída de un nodo del CESGA se repitió y acabó bien (8 dic., por la noche): no cambia las conclusiones.

### 7–8 de diciembre: un modelo del mundo que ve el viñedo en un mapa (experimento 30)

**Qué se ha pedido.** Preparar la segunda vía del análisis, mientras el experimento 29 sigue en marcha.

**El problema.** El modelo recibe el viñedo como 3 números: separación entre filas, ancho de cabecera y calles hasta el destino. Ese esquema solo sabe describir un tipo de parcela. Lo que no cabe en él (paredes en otro sitio, una cabecera que se estrecha) el modelo no lo puede saber, y cada forma nueva obliga a inventar un número más y a reentrenar, como pasó con el fin de calle oblicuo.

**Qué se prueba.** Se le tapan los 3 números y a cambio ve un mapa de lo que hay ocupado a su alrededor: una rejilla de 16 × 16 metros centrada en el vehículo, como la que daría un sensor que mira alrededor. Una red pequeña la resume. No se le enseña a copiar el mapa: aprende a predecir cómo cambiará lo que ve con cada orden, que es la idea de JEPA.

**Cómo se compara.** Dos variantes entrenadas igual, una con los 3 números y otra con el mapa, en viñedos con el fin de calle recto u oblicuo. Después, cuatro exámenes:
- dos con formas que las dos han practicado (fin de calle recto y oblicuo);
- dos con formas que ninguna ha visto y que los 3 números no saben describir: paredes laterales a 1 metro en vez de a 2, y una cabecera en cuña (más ancha por un lado que por el otro).

**Reglas fijadas antes de lanzar** (`experiments/30_latente_mapa/README.md`). El mapa sustituye a los números si en las formas conocidas no completa menos maniobras (margen de 2 puntos) ni choca más. Aparte se mide si aguanta mejor las formas nuevas. No se adopta ningún modelo: las dos variantes reciben los datos reales del vehículo, para medir solo el viñedo.

**Resultado (8 dic.).** Los 6 entrenamientos y los 13 exámenes acabaron bien. Maniobras completadas y, entre paréntesis, choques:

| Modelo | Viñedo recto | Fin de calle oblicuo | Paredes a 1 m | Cabecera en cuña |
|---|---|---|---|---|
| Con los 3 números | 72,9 % (17,3 %) | 70,9 % (15,2 %) | 51,6 % (47,4 %) | 68,9 % (22,4 %) |
| **Con el mapa** | **87,5 %** (7,4 %) | **83,4 %** (8,5 %) | **1,3 %** (40,3 %) | **86,1 %** (7,3 %) |
| Octava ronda (el adoptado) | 81,2 % (8,6 %) | 75,7 % (8,8 %) | 64,4 % (7,7 %) | no se puede |

- **En lo que ha practicado, el mapa sustituye a los números y además gana:** entre 12 y 15 puntos más y la mitad de choques. La regla fijada se cumple.
- **En la cabecera en cuña, que nadie había visto, también gana** (17 puntos más). El modelo con números choca contra el borde, que no ve.
- **Con las paredes más cerca, el modelo con mapa se viene abajo:** completa el 1 %. Ve las paredes (casi no choca con ellas), pero nunca había visto una tan cerca de la calle de destino: da vueltas, se queda a 1 metro de la meta y agota el tiempo o acaba rozando una fila.
- **Un dato inesperado:** al modelo con números le cuesta 16 puntos aprender también el fin de calle oblicuo (72,9 % en viñedos rectos, frente al 89,1 % del modelo que solo vio rectos). Al modelo con mapa no le cuesta (87,5 %).

**Con cuidado:** las repeticiones se dispersan mucho (el modelo con mapa va del 75 al 90 % según la repetición) y la peor fue la que menos tiempo de cálculo aprovechó. El mapa es ideal: sin zonas tapadas ni ruido.

**Decisión:** el mapa pasa a ser la forma de darle el viñedo al siguiente modelo del mundo. No se puede decir todavía que aguante cualquier forma nueva: para eso habría que entrenarlo con más variedad (por ejemplo, paredes a distintas distancias), en otro experimento. No se adopta ningún modelo: los dos recibían los datos reales del vehículo.

### 8–9 de diciembre: la memoria, entrenada con ruido de sensores (experimento 31)

**Qué se ha pedido.** Preparar el experimento que quedó pendiente al cerrar el 29, mientras el 30 sigue en marcha.

**El problema.** El modelo con memoria del experimento 29 sabe qué vehículo conduce sin el filtro escrito a mano, pero con ruido de sensores falla: completa unos 10 puntos menos y choca el doble; con la regla de parar, abandona la mitad de las maniobras. Un vehículo real tiene ruido, así que ese modelo no se puede adoptar.

**Qué se ha mirado antes de diseñar nada.** Con los exámenes que ya había:
- los modelos sin memoria, entrenados igual y también sin ruido, no notan el ruido (por ejemplo, 83 % sin ruido y 82 % con ruido);
- los modelos con memoria sí (91 % y 83 %).

El ruido entra por la memoria. Tiene sentido: la memoria mira cuánto avanza el vehículo cada décima de segundo, como mucho 8 centímetros, y el ruido de posición hace bailar esa cuenta unos 3 centímetros. Un modelo que nunca vio ese baile se lo cree.

**Qué se prueba.** El mismo modelo con memoria, entrenado con ruido de sensores. El nivel de ruido se sortea en cada maniobra, entre nada y el doble del que se usa en los exámenes, para que no aprenda un nivel concreto. Al modelo no se le dice cuánto ruido hay. No se añade ningún filtrado escrito a mano.

**Reglas fijadas antes de lanzar** (`experiments/31_latente_ruido/README.md`). Se mide por separado sin ruido y con ruido. Los tres modelos juntos, con la regla de parar, tienen que sustituir al mejor modelo con filtro (experimento 27) en las dos situaciones: no completar menos maniobras (margen de 2 puntos) ni chocar más. Si sale, se confirma una vez en un examen nuevo. Aunque se confirme, la octava ronda sigue siendo el modelo adoptado mientras esto solo esté medido en MuJoCo.

**Límites que ya se conocen.** El ruido de estos exámenes es el más sencillo: cada medida se equivoca por su cuenta. El error de un GPS de verdad dura segundos, y eso queda fuera de este experimento.

**Incidencia durante el entrenamiento (9 dic., 00:39).** La cuenta del superordenador alcanzó su tope de número de ficheros (300 000) y los entrenamientos de este experimento y del 32 se cortaron a la vez; no es un fallo del modelo. Cada entrenamiento deja unos 3 000 ficheros pequeños con los episodios que recoge, y los de los experimentos anteriores seguían ahí. Se juntaron los de los entrenamientos ya terminados en un solo fichero por entrenamiento, sin borrar información, y los entrenamientos se reanudaron desde su último punto guardado (a las 3,75 horas) por el tiempo que faltaba. El tiempo total de aprendizaje es el mismo, pero estos modelos tienen un corte en medio que los del experimento 29 no tuvieron; queda anotado como cautela.

**Resultado en el examen de desarrollo.** Maniobras completadas y, entre paréntesis, choques:

| Modelo | Sin ruido | Con ruido | Con el doble de ruido |
|---|---|---|---|
| Memoria sin entrenar con ruido (experimento 29) | 91,1 % (8,0 %) | 83,1 % (17,0 %) | 60,0 % (26,5 %) |
| **Memoria entrenada con ruido** | 92,7 % (4,7 %) | **92,9 %** (6,3 %) | 93,9 % (5,7 %) |
| Los 3 juntos con regla de parar (memoria con ruido) | 93,1 % (4,5 %) | **92,9 %** (4,5 %) | 92,6 % (5,5 %) |
| Los 3 juntos con regla de parar (filtro, experimento 27) | 94,2 % (3,2 %) | 93,3 % (3,0 %) | 89,2 % (6,5 %) |

- **El ruido ya no hunde a la memoria:** con ruido completa casi 10 puntos más que la del experimento 29 y choca la tercera parte.
- **Sin ruido no pierde nada** (88,9 % frente a 89,1 % sumando los dos terrenos sin ruido).
- **Los tres juntos, con la regla de parar, sustituyen al modelo con filtro** sin ruido y con ruido, que era lo que decidía: completan lo mismo (menos de 1 punto de diferencia) y no chocan más de forma significativa.
- **Un matiz:** comparado consigo mismo, el modelo completa lo mismo con ruido que sin él, pero choca algo más (6,3 % frente a 4,7 %). Por la letra de la regla fijada, esa comparación sale "no aguanta", aunque la diferencia es pequeña.

**Confirmación en un examen nuevo** (`eval_set_v10`, 1 200 escenarios, usado una sola vez):

| Modelo | Sin ruido | Con ruido |
|---|---|---|
| **Los 3 con memoria entrenada con ruido** | **92,1 %** (5,8 %) | **95,0 %** (3,2 %) |
| Los 3 con filtro (experimento 27) | 89,5 % (7,2 %) | 92,6 % (4,1 %) |
| Octava ronda (el adoptado) | 83,1 % (8,3 %) | 92,0 % (2,8 %) |

- **Confirmado:** sustituye al modelo con filtro en las dos situaciones. En este examen, además, completa unos 2,5 puntos más; en desarrollo empataban, así que esa ventaja hay que tomarla con cuidado.
- **Frente a la octava ronda:** 9 puntos más sin ruido y 3 más con ruido, sin chocar más.

**El punto débil: las maniobras imposibles.** Cuando la maniobra no se puede hacer, lo correcto es no intentarla. Este modelo la intenta y choca en el 27,5 % de esos casos sin ruido y en el 19,0 % con ruido. El modelo con filtro choca en el 18,3 % y el 7,7 %; la octava ronda, en el 10,6 % y el 5,6 %. La regla de parar, calculada con la cuenta que estaba fijada, apenas actúa en este modelo. La regla del experimento no lo recoge porque cuenta todos los choques juntos y las maniobras imposibles son pocas; en las posibles, este modelo es el que menos choca.

**Conclusión.** El modelo del mundo con memoria ya no necesita el filtro escrito a mano para saber qué vehículo conduce, tampoco con ruido de sensores: bastó con entrenarlo con ruido. Es el modelo que más maniobras completa de los medidos hasta ahora en MuJoCo. **El modelo adoptado no cambia**, por tres razones:
- choca más que la octava ronda en las maniobras imposibles, y eso hay que resolverlo antes;
- el ruido probado es el más sencillo (cada medida se equivoca por su cuenta); el error de un GPS real dura segundos;
- todo está medido solo en MuJoCo.

### 8–9 de diciembre: entrenar el modelo del mundo sin el planificador clásico (experimento 32)

**Qué se ha pedido.** Preparar la tercera vía del análisis del 7 de diciembre, mientras el experimento 31 sigue en marcha.

**El problema.** El modelo del mundo aprende apoyado en un planificador clásico (Hybrid A*), que le da un camino guía en cada escenario de entrenamiento. Ese apoyo entra por tres sitios:
- **el premio:** se le premia por avanzar a lo largo del camino guía;
- **las salidas:** la mitad de las maniobras de entrenamiento empieza en un punto del camino guía, para que vea pronto cómo se acaba una maniobra;
- **las demostraciones:** al principio copia a políticas que se entrenaron con ese mismo camino.

Depender del planificador obliga a tener uno para cada tipo de parcela, y los escenarios sin camino quedan fuera.

**Qué se prueba.** Quitar las tres piezas, una detrás de otra, para saber cuál cuesta:
1. el premio pasa a ser por acercarse a la meta en línea recta, sin decir por dónde;
2. además, las salidas a mitad de maniobra se consiguen colocando el vehículo en la meta y conduciéndolo al azar marcha atrás;
3. además, sin demostraciones.

El último modelo ya no usa el planificador para aprender (solo para elegir la lista de escenarios, que no se cambia).

**Reglas fijadas antes de lanzar** (`experiments/32_latente_sin_guia/README.md`). Se compara con el modelo equivalente que sí usa el camino guía (89,1 % de maniobras completadas). Se puede entrenar sin camino guía si el último modelo no completa menos (margen de 2 puntos) ni choca más. No se adopta ningún modelo: todos reciben los datos reales del vehículo.

**Lo que ya se sabe.** Es la vía con más riesgo: el primer modelo del mundo no aprendió sin guía. Y las salidas nuevas cubren menos: se quedan sobre todo en los últimos metros de la maniobra (a 2,8 metros de la meta de mediana, frente a 4,3 con el camino guía).

**Antes de lanzar** se midió, ya con la física de MuJoCo, de dónde salen los episodios: los que empiezan en un punto del camino guía quedan a 5,2 m de la meta de mediana; los que se fabrican conduciendo al azar desde la meta, a 2,7 m y mejor orientados, así que son salidas más fáciles. Los 9 entrenamientos tuvieron el mismo corte por el tope de ficheros que los del experimento 31 y se reanudaron igual; como les pasó a los nueve, la comparación entre ellos sigue siendo pareja.

**Resultado.** Maniobras completadas en el examen de desarrollo (entre paréntesis, choques). Cada modelo se entrenó 3 veces:

| Modelo | Las 3 repeticiones | La repetición que cuenta (la mediana) |
|---|---|---|
| Con camino guía (referencia) | 89,1 / 86,1 / 89,1 % | **89,1 %** (6,2 %) |
| 1. Sin el premio del camino | 70,2 / 86,5 / 75,0 % | **75,0 %** (15,6 %) |
| 2. Además, salidas desde la meta | 87,6 / 86,9 / 77,2 % | **86,9 %** (8,8 %) |
| 3. Además, sin demostraciones (nada del planificador) | 88,2 / 80,3 / 81,8 % | **81,8 %** (4,5 %) |

- **No se puede entrenar igual sin el camino guía.** El modelo sin nada del planificador completa 7 puntos menos que la referencia. Choca menos, pero porque muchas veces se queda dando vueltas hasta agotar el tiempo.
- **Aprende, pero de forma poco fiable.** Con camino guía las tres repeticiones quedan entre el 86 y el 89 %. Sin él, cada modelo tiene alguna repetición buena (86–88 %) y alguna mala (70–80 %). Las malas fallan sobre todo en los viñedos más estrechos.
- **Lo que más cuesta quitar es el premio**, no las salidas: al revés de lo que se esperaba. Las salidas desde la meta, aun siendo más fáciles, recuperan buena parte de lo perdido.
- **Sobre las demostraciones no se puede concluir:** con la repetición mediana quitar las demostraciones cuesta 5 puntos, pero juntando las tres repeticiones sale lo mismo con y sin ellas (83,9 % y 83,4 %).
- **Un aviso para el futuro:** durante el entrenamiento, los controles decían que las nueve repeticiones iban bien (84–91 %). Las repeticiones malas solo se ven en el examen.

**Decisión** (como estaba fijado): los siguientes modelos del mundo se siguen entrenando con el camino guía. Si se quiere volver a intentar, la pieza que hay que sustituir mejor es el premio. No hay más tandas en este experimento y no se adopta ningún modelo.

### 9 de diciembre: que el modelo del mundo sepa parar en las maniobras imposibles (experimento 33)

**Qué se ha pedido.** Preparar un experimento para el punto débil que dejó el 31: cuando la maniobra no se puede hacer, su modelo la intenta y choca más que los demás.

**Qué se ha mirado antes de diseñar nada.** Con los exámenes que ya había:
- **El modelo sí nota que la maniobra va mal.** La nota que se pone a sí mismo distingue las maniobras imposibles igual de bien que en los modelos anteriores.
- **Lo que falla es la regla que usa esa nota.** La regla abandona cuando la nota baja de un umbral. En este modelo, las maniobras largas que acaban bien pasan un rato con la nota muy baja; para no perderlas, el umbral queda tan bajo que casi nunca se abandona.
- **Subir el umbral no vale:** para evitar la mayoría de esos choques habría que perder 1 de cada 20 maniobras buenas.

**Qué se prueba.** Dos señales mejores, sacadas de los mismos modelos y sin entrenar nada:
1. **Que la nota baja dure:** abandonar solo si la nota lleva varias decisiones seguidas por debajo.
2. **El choque imaginado:** en cada decisión los modelos imaginan los 5 segundos siguientes. Si imaginan que la mejor orden que tienen acaba en choque, parar. Ese dato ya existía, pero iba mezclado dentro de la nota.

**Cómo se elige la regla.** Se conduce una vez sin regla, grabando la nota y los choques imaginados de cada decisión. Con esa grabación se puede contar qué habría pasado con cualquier regla sin volver a conducir (comprobado con la regla actual: acierta en los 3 000 episodios mirados). Se prueban unas 60 000 reglas y se elige la que deja menos choques en las maniobras imposibles **sin costar más maniobras completadas que la regla de ahora**.

**Reglas fijadas antes de lanzar** (`experiments/33_latente_parar/README.md`). La regla elegida se confirma una vez en un examen nuevo. Tienen que darse dos cosas: que el modelo siga sustituyendo al mejor modelo con filtro (experimento 27), y que choque en menos maniobras imposibles que con la regla de ahora. Se informa además de cuánto le falta para igualar a la octava ronda en esas maniobras. Si no sale, lo que queda es entrenar al modelo viendo maniobras imposibles. Aunque salga, la octava ronda sigue siendo el modelo adoptado mientras esto solo esté medido en MuJoCo.

**Límites que ya se conocen.** El precio ("lo mismo que cuesta la regla de ahora") está puesto a mano: cuántas maniobras vale evitar un choque es el criterio de seguridad pendiente con los directores, y por eso se dará la curva entera. Parar es quedarse quieto donde está: evita el golpe, no resuelve la maniobra.

**Qué regla ha salido.** Parar cuando 2 de los 3 modelos imaginan un choque durante 1 segundo seguido. Contado sobre la grabación (4 200 episodios), deja 69 choques en maniobras imposibles donde la regla anterior dejaba 341 y no usar regla, 459. Que la nota baja dure no aporta nada (230 choques frente a 232 con la nota sola).

**Qué ha pasado al conducirla de verdad, en el examen nuevo** (`eval_set_v11`, 1 200 escenarios, usado una sola vez):

| | Regla anterior | **Regla nueva** | Modelo con filtro (exp. 27) | Octava ronda |
|---|---|---|---|---|
| Maniobras completadas, sin ruido | 91,9 % | **91,7 %** | 90,4 % | 83,3 % |
| Maniobras completadas, con ruido | 94,2 % | **94,6 %** | 93,0 % | 92,3 % |
| Choques en las maniobras imposibles | 29,8 % | **12,1 %** | 21,4 % | 8,1 % |

- **Se cumplen las dos condiciones fijadas:** sigue sustituyendo al modelo con filtro, y choca en menos maniobras imposibles que con la regla anterior (51 frente a 125 de 420).
- **Cuesta lo mismo que la regla anterior** en maniobras completadas.
- **Frente a la octava ronda:** completa más maniobras y, en las imposibles, choca algo más. Esa diferencia no es significativa (p = 0,06), así que no se puede decir ni que la iguale ni que sea peor.

**Qué significa.** El modelo del mundo sabía que iba a chocar; lo que faltaba era preguntárselo directamente en lugar de mirar solo la nota. Es la mejor configuración del modelo del mundo hasta ahora y cierra el punto débil que dejó el experimento 31.

**Lo que queda abierto.**
- **Parar a mitad de maniobra no siempre evita el golpe:** 34 de los 304 episodios que para chocan mientras frenan.
- **"Imposible" quiere decir que el planificador clásico no encuentra maniobra de 5 tramos o menos.** Estos modelos completan parte de esas maniobras con más tramos, y la regla también corta algunas que habrían acabado bien.
- **El precio sigue puesto a mano.** Pagando el doble de maniobras, los choques en imposibles bajarían a la mitad otra vez (33 frente a 69 en la cuenta). Esa curva es lo que hay que llevar a los directores para fijar el criterio de seguridad.
- **La octava ronda sigue siendo el modelo adoptado:** todo esto está medido solo en MuJoCo y con ruido de sensores sencillo.

### 9 de diciembre: una física que el modelo no ha visto, y reajustarlo con registros (experimento 34)

**Qué se ha pedido.** La única vía sin empezar de las cinco del 7 de diciembre: usar una física que el modelo no ha visto como si fuera "el vehículo real", y ver si se puede reajustar con unos minutos de conducción grabada.

**Por qué importa.** Todo lo confirmado del modelo del mundo está medido en terrenos de la misma familia que los de su entrenamiento. Es su punto más débil ante cualquiera que pregunte si funcionará fuera de la simulación.

**Qué se prueba, en dos pasos.**

1. **Cuánto pierde.** Sin entrenar nada, el mejor modelo del mundo se examina en tres físicas nuevas:
   - **actuadores con fallos:** ruedas descentradas, dirección lenta, tope de giro recortado a un lado y un avance distinto del que marcan las ruedas;
   - **barro:** menos agarre del que ha visto nunca;
   - **ladera:** más pendiente de la que ha visto nunca.

   De paso se mide por primera vez en el simulador propio, que es donde está medida la octava ronda.
2. **Cuánto recupera con registros.** En la física donde más pierda, el modelo conduce 3 horas tal como lo haría desplegado y se graba lo que miden los sensores y las órdenes que da. Con los primeros 10, 30 o 180 minutos se reajusta sin conducir más, de dos formas: solo la parte que predice qué pasará, o todo el modelo. Como referencia de lo máximo alcanzable, los mismos modelos siguen entrenando hora y media dentro de esa física.

**Reglas fijadas antes de lanzar** (`experiments/34_latente_fisica_nueva/README.md`). Decide una pregunta: si media hora de registros, reajustando solo la parte que predice, mejora al modelo en la física nueva sin que olvide lo que hacía en el campo de siempre. Si algún reajuste lo consigue, se confirma una vez en un examen nuevo. No se adopta ningún modelo con este experimento.

**Mi pronóstico, escrito antes:** perderá en barro y en ladera; reajustar solo la parte que predice ayudará poco, porque el modelo seguirá proponiendo las mismas órdenes; lo más probable es que la pregunta principal salga que no.

**Límites que ya se conocen.** Las tres físicas las he definido yo, sin medidas de un vehículo. Los registros los conduce el propio modelo, sin probar cosas nuevas, así que casi no contienen choques. Y todo sigue siendo simulación.

**Primer paso, hecho: cuánto pierde.** Maniobras posibles completadas (537 posibles; sin ruido de sensores):

| Dónde | Modelo del mundo | Modelo con filtro | Octava ronda |
|---|---|---|---|
| Campo, lo entrenado | 93,3 % | 94,2 % | 88,8 % |
| Actuadores con fallos | 91,6 % | 92,0 % | 85,7 % |
| Barro | 94,8 % | 94,4 % | 80,8 % |
| Ladera | **82,3 %** | 87,2 % | 73,4 % |
| Simulador propio | 92,4 % | 92,4 % | 93,1 % |

- **Solo cae en la ladera:** 11 puntos menos, y choca en el doble de escenarios. Los fallos de los actuadores y el barro no le afectan de forma significativa.
- **Lo que le cuesta es la pendiente, no el agarre.** En el barro, que es casi llano, completa incluso algo más que en campo.
- **Aguanta mejor que la octava ronda,** que pierde 3 puntos con los actuadores, 8 en el barro y 15 en la ladera.
- **En la ladera el modelo con filtro lo hace mejor** (87,2 % frente a 82,3 %), aunque choca más.
- **En el simulador propio, medido por primera vez,** el modelo del mundo empata con la octava ronda en maniobras (92,4 % frente a 93,1 %) pero choca más (2,7 % frente a 0,3 % de los escenarios). No basta para adoptarlo.
- **Mi pronóstico:** acerté en la ladera y los actuadores; fallé en el barro y en el simulador propio, donde esperaba que quedara por debajo.

**Segundo paso, hecho: reajustar con registros en la ladera. No funciona.**

| Modelo (con su regla de parar) | Completa en ladera | Choca en ladera | Completa en campo | Choca en campo |
|---|---|---|---|---|
| Sin reajustar | 82,3 % | 6,7 % | 91,1 % | 4,2 % |
| Reajustado con 30 min, solo la parte que predice | 82,1 % | 7,0 % | 91,2 % | 5,2 % |
| Reajustado con 30 min, todo | 79,1 % | 7,2 % | 89,7 % | 5,0 % |
| Reajustado con 3 horas, todo | 88,1 % | 8,7 % | 91,4 % | 6,4 % |
| Seguir entrenando en la ladera (referencia) | 80,1 % | 1,5 % | 83,3 % | 1,7 % |

"Campo" suma aquí los dos terrenos del examen de siempre, el suave y el duro; por eso el modelo sin reajustar sale con 91,1 % y no con el 93,3 % de la tabla anterior, que es solo el suave.

- **La pregunta que decidía sale que no:** con media hora de registros, reajustar la parte que predice deja el modelo igual.
- **Ningún reajuste cumple la regla.** El único que mejora en la ladera (3 horas, todo el modelo) choca más en el campo de siempre. No hay nada que confirmar y el examen nuevo queda sin usar.
- **El motivo:** el modelo ya predecía la ladera casi tan bien como el campo, así que los registros apenas le enseñan nada.

**Lo que explica el resultado (comprobación hecha después, fuera de las reglas).** Repetí el examen de la ladera quitando la regla de parar:

| Modelo, sin regla de parar | Completa en ladera | Choca en ladera |
|---|---|---|
| Sin reajustar | 90,9 % | 9,5 % |
| Reajustado con 3 horas, todo | 90,3 % | 12,2 % |
| Seguir entrenando en la ladera | 94,4 % | 4,8 % |

- **Conducir en la ladera le cuesta 4 puntos, no 11.** Los otros 8 los quita la regla de parar: abandona 64 maniobras posibles, de las que 44 se habrían completado.
- **Lo que salta es el aviso de choque.** En la pendiente los modelos imaginan un choque el doble de veces que en campo, y dos de cada tres de esos avisos son falsos: la maniobra se habría completado.
- **Lo que parecía una mejora del reajuste de 3 horas no es conducir mejor:** es que con él la regla salta menos. Por eso también choca más en las maniobras imposibles (31,7 % frente a 12,7 %).
- **Seguir entrenando en la ladera sí enseña a conducirla** (94,4 %), pero olvida el campo y deja la regla descalibrada.

**Conclusión.** El modelo del mundo aguanta fallos de actuadores y barro sin haberlos visto, y mejor que la octava ronda. En una pendiente fuerte lo que falla no es el modelo sino la regla de parar, que no se traslada a un terreno nuevo. Reajustar con registros de conducción, tal como estaba planteado, no lo arregla.

**Lo que queda abierto:** recalibrar la regla de parar en la física nueva, que es lo que más maniobras cuesta; y probar registros que incluyan fallos, porque los grabados casi no tienen choques.

**Estado:** terminado. No se adopta nada; la octava ronda sigue siendo el modelo adoptado.

### 9 de diciembre: recalibrar el aviso de choque en un terreno nuevo (experimento 35)

**De dónde sale.** En la ladera del experimento 34, la regla de parar abandona maniobras que el modelo sabe hacer: le cuesta 8,6 puntos, frente a 1,5 en campo. Al mirarlo de cerca, lo que salta es el aviso de choque, no la nota. En la pendiente, dos de los tres modelos imaginan un choque el doble de veces que en campo, y dos de cada tres de esos avisos son falsos.

**Qué se prueba.** Al llegar a un terreno nuevo, el vehículo haría unas maniobras de calibración, con la regla apuntando lo que habría avisado pero sin actuar. Con 30 minutos (o 3 horas) de esas maniobras se ajusta cuántos modelos tienen que imaginar el choque y durante cuánto tiempo seguido. Se prueba de dos formas:

- **sabiendo cómo acabó cada maniobra de calibración:** la regla que más choques habría evitado sin perder más maniobras que en campo;
- **sin saberlo:** la regla que avisa con la misma frecuencia que en campo.

**Dónde se comprueba.** En la ladera, en una física que nunca se ha examinado (ladera con los actuadores con fallos), y en campo, barro y actuadores, donde la regla ya funcionaba y no debe estropearse.

**Reglas fijadas antes de lanzar** (`experiments/35_regla_fisica_nueva/README.md`). Una recalibración sirve si mejora en la ladera, no empeora en la física nueva y no estropea las demás. Si alguna sirve, se confirma una vez en el examen nuevo que quedó sin usar. No se entrena nada y no se adopta ningún modelo.

**Resultado: no funciona.** Maniobras posibles completadas en la ladera, sin ruido, y escenarios con choque:

| Modelo | Completa | Choca | Choca en las imposibles |
|---|---|---|---|
| Con la regla actual | 82,3 % | 6,7 % | 12,7 % |
| Regla recalibrada (las cuatro formas) | 88–90 % | 8,5–9,2 % | 33–40 % |
| Sin regla | 90,9 % | 9,5 % | 39,7 % |
| Modelo con filtro | 87,2 % | 9,8 % | 25,4 % |
| Octava ronda | 73,4 % | 15,8 % | 12,7 % |

- **Recalibrar recupera las maniobras que la regla abandonaba, pero se pierde la protección.** En las maniobras imposibles vuelve a chocar como si no hubiera regla. En la física que nunca se había examinado pasa lo mismo.
- **Ninguna de las cuatro formas cumple la regla fijada.** En algún terreno donde la regla ya funcionaba también choca más. No hay nada que confirmar; el examen nuevo sigue sin usar.
- **Mi pronóstico acertó** en que recuperaría maniobras a cambio de choques. **Falló** en que fuera a servir.

**Por qué (comprobación hecha después, fuera de las reglas).** En campo, el aviso de choque separa bien: por cada maniobra buena que para, evita tres choques en maniobras imposibles. En la pendiente es al revés: para dos maniobras buenas por cada choque que evita, se ajuste como se ajuste. El modelo imagina choques tanto en las maniobras que van a salir bien como en las que van a salir mal, y mover el umbral no lo arregla. Haría falta que el modelo aprendiera de choques en ese terreno, y ni los registros del experimento 34 ni las maniobras de calibración los tenían.

**Lo que sí sale:** con el aviso aflojado, el modelo del mundo en la pendiente empata con el modelo con filtro y supera con claridad a la octava ronda, salvo en las maniobras imposibles. Decidir entre proteger las imposibles o completar más posibles es justo el criterio de seguridad pendiente con los directores.

**Estado:** terminado, sin candidato. La octava ronda sigue siendo el modelo adoptado.

### 9 de diciembre: examen final para el paper (experimento 36)

**Por qué.** Antes de redactar el paper, las cifras salían de exámenes distintos, y alguna solo del examen de desarrollo, que está muy usado. Este experimento examina **una sola vez**, en un examen que nadie ha tocado, a los seis sistemas del trabajo en las mismas once condiciones. De ahí saldrá la tabla principal del paper.

**Los sistemas:**

- el planificador clásico, sin nada aprendido;
- una sola política aprendida;
- la octava ronda (el modelo adoptado);
- los dos conjuntos de modelos del mundo confirmados;
- el último de ellos sin la regla de parar.

**Las condiciones:** el simulador propio (con y sin ruido y fallos de actuadores), MuJoCo en campo, y las cuatro físicas que ningún modelo ha visto.

**Afirmaciones fijadas antes de lanzar, con mi predicción:**

- El modelo del mundo supera a la octava ronda en MuJoCo, en campo y en las físicas nuevas.
- En el simulador propio no la sustituye, porque choca más.
- Hace lo mismo que el conjunto anterior con filtro de partículas.
- Los sistemas aprendidos superan al clásico.

Lo que no se cumpla se presentará como no confirmado.

**Resultado (10 de diciembre): se cumplen las seis afirmaciones.**

| Sistema | MuJoCo, campo | MuJoCo, físicas nuevas (de peor a mejor) | Simulador propio |
|---|---|---|---|
| Planificador clásico | 45–48 % | 43–49 % | 40–46 % |
| Una sola política aprendida | 57–64 % | 52–62 % | 60–66 % |
| Octava ronda (adoptada) | 73–92 % | 67–87 % | 90–93 % |
| Modelo del mundo con regla de parar | 86–94 % | 79–93 % | 89–93 % |

*Porcentaje de maniobras posibles completadas, en un examen de 1 200 escenarios que nadie había tocado.*

- **En MuJoCo** el modelo del mundo completa más maniobras y choca menos que la octava ronda, en campo y en las cuatro físicas que nunca ha visto. Por ejemplo, en barro: 93 frente a 80 % de maniobras, y 2 frente a 10 % de choques.
- **En el simulador propio,** donde se desarrolló la octava ronda, empatan en maniobras, pero el modelo del mundo choca algo más: 2 frente a 1 % de escenarios.
- **Los dos superan con mucho al planificador clásico** y a una sola política aprendida, que no sabe pararse ante una maniobra imposible.
- **La regla de parar** cuesta unos 2 puntos de maniobras y quita dos tercios de los choques en las maniobras imposibles. En ladera cuesta más: de 8 a 10 puntos.

Esta es la tabla principal del paper. Qué sistema se presenta como propuesta depende del criterio de seguridad, que está pendiente con los directores.

## 5. Limitaciones actuales

- **El paso A solo funciona en su escenario exacto.** Es lo esperado para la referencia inferior. Entrenar con variedad lo corrige en parte: B–F dejan de memorizar, pero una política sola se queda en torno al 60 % de las maniobras posibles (70 % con la receta nueva y 4 veces más datos, 26 de noviembre).
- **El entrenamiento falla a veces.** El currículo que retrocede arregló el atasco del paso A (A2: 5 de 5), pero siguen saliendo repeticiones malas: una de E necesitó 15 millones de pasos y la repetición 0 de E_full no aprendió bien. Además, repetir un entrenamiento no daba el mismo resultado, porque la semilla del simulador se ignoraba; está corregido para los entrenamientos nuevos (17 de noviembre).
- **Conduce a golpes.** Lleva el volante casi siempre al tope y la velocidad a tirones (se ve en las gráficas). En simulación funciona, pero para el vehículo real habrá que premiar una conducción más suave. La receta nueva de entrenamiento (26 de noviembre) lo agrava: mueve el volante más del doble de bruscamente.
- **Depende de caminos guía precalculados.** B–F entrenan con una biblioteca fija de unos 2.000 escenarios, cada uno con su camino del planificador. Sin planificador no hay entrenamiento, y los escenarios sin un camino de 5 tramos o menos no se entrenan.
- **En un vehículo ideal, la solución clásica con el vehículo exacto gana** (66 % frente a 58 %), aunque es más lenta. Con dinámica no modelada gana el aprendizaje (53 % frente a 43 % con las perturbaciones máximas).
- **Estimar mejor el vehículo no se traduce en más maniobras completadas** (E_full, A-RMA, identificación mientras conduce). El motivo: el alumno F_pert ya rinde como el oráculo con el vehículo exacto, así que el límite está en la política. La excepción es imaginar la maniobra (experimento 10): ahí el vehículo correcto vale entre 1,5 y 3 puntos y casi todos los choques.
- **Tampoco está en el camino guía:** reentrenar con uno que deja más margen a las filas no cambia nada, porque la política no lo sigue de cerca.
- **Simular antes de actuar necesita un modelo del vehículo y cálculo a bordo.** El experimento 10 usa el mismo modelo que la solución clásica, más 10 a 70 políticas entrenadas. Cada decisión tarda de 90 a 465 ms en un núcleo del CESGA. Con el vehículo real habrá que comprobar que el modelo nominal se parece lo bastante, y que el ordenador del Twizy llega a tiempo.
- **Con lo que no conoce, pierde algo y vuelve a chocar.** En el examen de robustez (17 de noviembre), con ruido de sensores y dinámica desconocida a la vez, completa el 89,1 % en lugar del 93,7 % y choca en el 3,8 % de los escenarios. Las magnitudes son provisionales, y el examen sigue sin cubrir vehículos de otra anchura.
- **Unos 6 puntos del resultado son maniobras de más de 5 tramos,** más largas de lo que el examen considera aceptable.
- **Nunca da la vuelta en bombilla:** siempre retrocede, aunque en cabeceras profundas ir solo hacia delante sería hasta el doble de rápido. Las paredes laterales artificiales del simulador, a 2 m, lo dificultan.
- **El simulador solo describe vehículos tipo coche y viñedos de filas rectas y paralelas.** Desde el 17 de noviembre admite un fin de calle oblicuo, pero no cabeceras en cuña ni fines de calle curvos. El modelo no percibe obstáculos: recibe su posición y, como mucho, 3 números del viñedo.
- **Con el fin de calle oblicuo pierde a partir de 20°.** Sin reentrenar completa el 81–83 % con ±20° y el 58–72 % con ±30°. Con las políticas del experimento 13 en la reserva sube al 85–90 % y al 80–82 %, todavía por debajo del 93,5 % con 0°.
- **Las políticas solas no aguantan otro vehículo** (17 de noviembre): con un vehículo más ancho, más largo o más lento pierden de 8 a 32 puntos. El planificador sí aguanta, porque imagina con las medidas reales, pero hay que decirle cuánto tiempo imaginar.
- **No aprovecha el sitio extra:** sin paredes laterales solo completa el 15 % de los escenarios que pasan a ser posibles, y sigue sin dar la vuelta en bombilla.
- **Destilar el planificador en una sola red se queda lejos:** 65 ± 5 % en el examen (seis destilaciones), frente al 93,7 %; con memoria, 67–72 % y más choques.
- **Lo aprendido sin etiquetas apenas aporta al mejor modelo** (25 de noviembre): su simulador interno está escrito a mano. Solo la corrección aprendida mientras conduce suma maniobras.
- **La solución clásica con la que se compara es floja frente a lo publicado** (43–66 %, frente a 15–16 de 16 con Hybrid A* + optimización), y no recibe ni el filtro ni el simulador interno.
- **Todo se ha medido en nuestro propio simulador,** incluida la dinámica "desconocida", que escribimos nosotros. Desde el 28 de noviembre hay una medida en otro motor de física (MuJoCo, experimento 20): ahí el mejor modelo completa el 74–90 % y choca en el 4–12 % de los escenarios, y la corrección que aprende mientras conduce perjudica. Sigue siendo simulación.
- **Con errores de GPS que duran, vuelve a chocar** (25 de noviembre): del 1 % al 2,8 % de los escenarios, y al 5,2 % si además hay dinámica desconocida, casi siempre contra una fila. El planificador da su posición por buena y no deja más margen cuando sabe menos.

## 6. Decisiones pendientes

- **El criterio de seguridad para adoptar un modelo nuevo** (28 de noviembre). Se exige que, en cada condición por separado, el límite superior del 95 % de los choques de más quede por debajo de 1 punto. Con 1 200 escenarios eso solo lo cumple un modelo que choque igual o menos que el actual. Dos candidatos seguidos (experimentos 17 y 19) completan 3–5 puntos más y se quedan fuera por 4 escenarios, sin diferencia demostrada. Opciones: mantenerlo, medirlo con más escenarios o juntando condiciones. Si se cambia, hace falta un examen nuevo.
- **Qué hacer con la receta nueva de entrenamiento** (26 de noviembre). Sus políticas ya se han probado en la reserva del planificador (experimento 15): completa más, pero choca más en la condición más dura. Quedan dos caminos: construir un entorno de entrenamiento más rápido para darle muchos más datos, o pasar al modelo del mundo híbrido.
- **Con qué examen se dan las cifras finales** (26 de noviembre). Ya hay un examen nuevo de 1 200 escenarios (`eval_set_v3`), usado solo para la réplica del experimento 15. El mejor modelo rinde en él entre 1 y 4 puntos menos que en el de 600, que se ha usado en muchos experimentos. Habría que decidir cuál es el de referencia a partir de ahora.
- **Calles estrechas.** Con el tamaño del Twizy, las calles más estrechas del rango de la propuesta (1,8 m) apenas dejan margen, y ~10 % de los escenarios aleatorios empiezan ya chocando. Opciones: subir el mínimo, variar también la anchura del vehículo o descartar los escenarios imposibles.
- **Criterios del examen (decisiones provisionales, a confirmar con los directores):** cuánto se sale de rango cada situación fuera de distribución, la definición de maniobra posible (como mucho 5 tramos) y "reconocer un caso imposible" = no chocar en él. La política no tiene una acción explícita de "abortar"; habría que valorar si añadirla.
- **Preguntas para el grupo del CSIC:** si ya usan ROS 2; cómo se envían exactamente las órdenes; cuánto tarda de verdad el cambio de marcha; ángulo máximo de las ruedas; si tienen simulador; y si hay registros para medir cuánto tarda el vehículo en responder.
- **Qué se exige para dar una maniobra por buena** (17 de noviembre). Hoy basta llegar a 0,30 m y 10° del objetivo. La alternativa es exigir que el vehículo avance unos metros dentro de la calle sin tocar.
- **Las paredes laterales del simulador.** Están a 2 m de la maniobra y no existen en un viñedo real. Quitarlas o alejarlas cambia qué maniobras son posibles, y por tanto el examen.
- **Qué entra en el examen:** si se añaden giros a izquierdas, ruido en los sensores y perturbaciones reservadas que el modelo no conozca, y si se hace un examen nuevo para las cifras finales.
- **Si el límite de 5 tramos cuenta también para los aciertos.** Hoy solo decide qué escenarios son posibles: en la repetición 0 sin perturbaciones, 11 de los 258 aciertos del mejor modelo usan más de 5 tramos (hasta 9).

## 7. Próximos pasos

0. **Imaginar antes de actuar (experimento 10):** hecho. Del 58 % al 80 % de maniobras completadas con 10 políticas, al 85 % con 70, al 89 / 85 / 80,5 % identificando el vehículo con un filtro de partículas, y al **95 / 92 / 87,5 %** retrocediendo y volviendo a intentarlo en vez de quedarse parado, con choques por debajo del 1 %. Falta medir cuánto tarda cada decisión en un ordenador como el del Twizy.
1. **Modelo del mundo aprendido (experimento 04):** hecho. Prevé los choques (AUC 0,94). Como alarma de parada reduce los choques de F_pert a menos de la mitad sin perder maniobras; como escudo o planificador (MPPI) no mejora. Queda probar la alarma junto al relevo híbrido y, si se sigue con MPPI, darle un coste a largo plazo (el crítico de PPO o la distancia al camino guía).
2. **Solución híbrida clásica + aprendida:** hecha. El relevo es la mejor variante: el oráculo supera a sus dos piezas, y el desplegable solo a la clásica. El selector no aporta. El residual necesitaría una replanificación más barata para poder entrenarse (por ejemplo, reconectar con el plan con una curva de Reeds-Shepp en lugar de Hybrid A*).
3. Volante por velocidad de giro: hecho; reduce la brusquedad a la mitad, pero pierde en los casos límite. Falta fijar el límite con el dato real del Twizy.
4. Alarma de movimiento real: hecha; detecta la dinámica no modelada (AUC 0,84) pero no los choques. Queda integrarla como aviso al operador o como disparador de la identificación mientras conduce.
5. *(Aplazado, decisión del 5 de noviembre)* Prueba en el Twizy real a través de ROS. Se deja para más adelante; hasta entonces el trabajo sigue en simulación.
6. **Fallos de código y examen de robustez (experimento 11):** hecho (17 de noviembre). El resultado se sostiene en el examen nuevo y cumple el criterio de robustez, con una caída de 4,6 puntos y un 3,8 % de choques en la condición más dura. Reentrenar con las correcciones no cambia el resultado. Queda fijar las magnitudes del ruido y de la dinámica desconocida con datos del Twizy.
7. **Destilar el planificador en una sola red (experimento 12):** hecho con 4 rondas (17 de noviembre). La red sola completa el 80–82 % en escenarios de entrenamiento y hasta el 73,0 % en el examen nuevo, con pocos choques y 9 ms por paso; no sustituye al planificador. Cuatro rondas más no la mejoran: no le faltan datos. Siguiente: darle memoria, destilar también fuera de rango y probar que conduzca la red y el planificador intervenga solo cuando se pare.
8. **Tres tandas de experimentos (17 de noviembre):** hechas. Funcionan el planificador perezoso, preferir maniobras cortas y la corrección aprendida mientras conduce; juntas dan la séptima ronda. No funcionan puntuar con el peor caso, la red destilada al volante, la memoria en la red destilada (choca más), la prórroga del entrenamiento ni el giro en bombilla.
9. *(Siguiente, sin empezar)* Para que el modelo aproveche más sitio y gire en bombilla hay que **entrenar políticas que sepan hacerlo**: sin paredes laterales y con caminos guía solo hacia delante. Y que el tiempo que imagina el planificador se escale con el vehículo en lugar de ser fijo.
10. **Fin de calle oblicuo, medido sin reentrenar:** hecho (17 de noviembre). El mejor modelo aguanta ±10° y pierde a partir de 20°. **Experimento 13: hecho.** Con 10 políticas entrenadas con el ángulo variado en la reserva, +11 puntos de media con ±20° y ±30°, sin perder nada con 0° ni con ±10°. *(Sin empezar)* Añadir también las políticas entrenadas desde cero, que solas son mejores. *(Sin empezar)* Probar la solución clásica como un candidato más de la reserva.
11. *(Propuesto el 17 de noviembre, sin empezar)* Generalizar el modelo: que perciba su entorno. Describir el vehículo sin unidades ya no parece necesario para el planificador (aguanta otros tamaños y velocidades), pero sí para las políticas solas.
12. *(Propuesto el 25 de noviembre; los cimientos tienen veredicto en el experimento 14, salvo la solución clásica fuerte y el examen ajeno, sin empezar)* **Fase siguiente: modelo del mundo aprendido.** Primero los cimientos (entrenamiento masivo y normalizado, solución clásica fuerte, examen ajeno). Después, un modelo del mundo a dos escalas: el híbrido, que aprende sin etiquetas lo que la bicicleta no explica, y el modelo por tramos, que predice cómo acaba cada política y permite planificar lejos. En paralelo, una reserva de políticas diseñada para ser distintas. Detalle en la entrada del 25 de noviembre.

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
| **Giro en bombilla (*bulb turn*)** | Dar la vuelta solo hacia delante, abriéndose antes hacia el lado contrario. |
| **Giro con marcha atrás (*fishtail*)** | Dar la vuelta avanzando, retrocediendo y volviendo a avanzar. |
| **Semilla** | Número que fija el azar de un entrenamiento, para poder repetirlo. |
| **Modelo del mundo** | Red que aprende a predecir qué pasará si el vehículo da ciertas órdenes. Sirve para "imaginar" antes de actuar sin un simulador escrito a mano. |
| **Aprender sin etiquetas (autosupervisado)** | Aprender solo de lo que el vehículo observa (por ejemplo, del error al predecir su propio movimiento), sin que nadie le diga la respuesta correcta. |
| **Sim-to-real** | Llevar al vehículo real lo aprendido en simulación. |

## 14 dic 2026 · Experimento 37: ¿enseñar a TurnWM a girar en bombilla? (preparado, no lanzado)

**La pregunta.** TurnWM nunca gira en bombilla (solo hacia delante, abriéndose hacia el lado contrario): en las 94 maniobras del examen final donde cabe, siempre usa marcha atrás. La idea era entrenarlo con caminos guía que fueran bombillas cuando la bombilla se conduce antes, y con las paredes laterales a 6 m en vez de 2 m.

**Lo que se vio antes de lanzar.** Se midió cuánto tarda de verdad cada cambio de sentido en el examen final: unos 3 s. Con eso, en 4 cabeceras hondas donde la bombilla cabe, la bombilla tarda 20–26 s y la maniobra de 3 tramos 17–22 s. TurnWM ya hace esas maniobras en unos 20 s. Con este vehículo (lento hacia delante y con un cambio de marcha rápido), la bombilla no ahorra tiempo.

**Decisión.** Así no se lanza: la biblioteca casi no tendría bombillas.

**Segunda versión (lanzada el 14 dic a las 15:47).** Se pidió enseñarla igualmente, no por tiempo sino porque con un apero o un remolque la marcha atrás es incómoda: el camino guía es una bombilla siempre que quepa, y cada cambio de sentido resta 6 en el premio en vez de 2. Se acepta que tarde como mucho 5 s más de media, sin perder maniobras ni chocar más. Detalle y reglas en `experiments/37_bombilla/README.md`.

**Resultado (15 dic).** No aprende la bombilla: en las 25 maniobras del examen donde cabe, hace siempre la maniobra de 3 tramos. La bombilla cabe en muy pocos escenarios (74 de 1 999 en el entrenamiento, el 3,7 %), así que casi no la ve. Lo que sí consigue el castigo por cambio de sentido es que haga menos cambios (2,2 tramos de media frente a 2,8) y tarde algo menos (23,7 s frente a 24,6 s), sin perder maniobras ni chocar más de forma significativa. No se adopta.

**Tercera versión (lanzada el 15 dic a las 11:25).** Lo mismo, pero entrenando con muchas más bombillas: se añaden 4 000 viñedos sorteados solo donde la bombilla puede caber, quedándose con los que tienen camino guía en bombilla. Se espera que entre el 30 y el 45 % del entrenamiento sean bombillas, frente al 3,7 % de antes. Mismas reglas y mismo examen de desarrollo.

**Resultado (15 dic).** Esta vez sí aprende la bombilla: la hace en 18 de las 23 maniobras que completa donde cabe (antes, ninguna). Tarda unos 5 s más en ellas, como se esperaba. Pero no pasa las reglas fijadas: en el simulador propio completa 2,5 puntos menos de maniobras, y el límite era 2. Además, si las paredes laterales están a 2 m en vez de a 6 m, choca en uno de cada tres escenarios: el modelo no recibe la distancia a esas paredes y no puede saber si tiene sitio para abrirse. No se adopta; TurnWM sigue igual. Experimento cerrado el 16 dic.

## 16 dic 2026 · Experimento 38: un rival más fuerte para el paper (ajustado, examen sin lanzar)

**La pregunta.** El único método ajeno con el que se comparaba el paper planifica el giro una vez y no corrige. Es un rival fácil y un revisor lo diría. Se ha programado uno más serio, sin nada aprendido: MPPI, que en cada instante prueba en simulación cientos de formas de conducir los próximos segundos y se queda con una mezcla de las mejores. Se le da la misma información sobre el vehículo que a nuestro planificador.

**El segundo añadido.** Nuestro planificador lleva una corrección aprendida que en MuJoCo le perjudica. Para que la comparación con el modelo del mundo sea justa, se mide también sin ella.

**Resultado en los escenarios de desarrollo.** La mejor de las cinco versiones de MPPI completa el 80 % de los giros posibles y casi no choca (0,8 %); lo que falla es por quedarse sin tiempo. En MuJoCo, el modelo del mundo completa el 93,3 %, el planificador sin la corrección el 90,9 % y con ella el 88,8 %. Quitarla acerca el planificador al modelo del mundo, que sigue por delante por poco.

**Qué falta.** El examen final de estos dos sistemas, con las reglas ya escritas en `experiments/38_mppi/README.md`. Usa los mismos escenarios que el examen del 10 de diciembre, y el paper tendrá que decir que se añadieron después.

## 17 dic 2026 · Experimento 38: el modelo del mundo gana también al rival más fuerte

**Qué se ha hecho.** Se ha pasado el examen final a los dos sistemas preparados ayer: MPPI (un control clásico que simula muchas formas de conducir y mezcla las mejores, sin nada aprendido) y nuestro planificador sin su corrección. Son los mismos 1200 escenarios y las mismas 11 condiciones de la tabla principal del paper.

**Resultado.** El modelo del mundo supera a MPPI en las ocho comparaciones: completa entre 11 y 24 puntos más de giros posibles y en ninguna choca más. El planificador también supera a MPPI en el simulador propio. MPPI casi nunca falla por chocar, sino por quedarse atascado a medio giro hasta que se acaba el tiempo. También es más lento: cuando completa un giro tarda unos 31 s, frente a 23 s del modelo del mundo.

**Frente al planificador sin la corrección.** La ventaja del modelo del mundo se reduce, pero se mantiene. En terreno de campo completa el 90,1 % frente al 86,1 %, y con barro el 93,4 % frente al 81,8 %, con menos de la mitad de choques. En la condición más dura, ladera con actuadores defectuosos, la diferencia en giros (78,7 frente a 76,3 %) no es concluyente, aunque choca menos de la mitad. Es la única de las 15 predicciones que no se cumple.

**Qué hay que decir con cuidado.** Estos escenarios ya se habían usado el 10 de diciembre, así que el paper debe decir que los dos sistemas se añadieron después. En el simulador propio, cuando la maniobra es imposible, MPPI choca menos que el modelo del mundo (1,5 % frente a 6,9 %).

**En el paper.** Los dos sistemas ya están en la versión reestructurada (`paper2_revised_v2`), en local y en Overleaf: tablas, descripción del método, resultados, limitaciones, resumen y conclusiones. El texto dice que se añadieron después de conocer los demás resultados.

## 17 dic 2026 · El paper, sin huecos pendientes que no necesiten experimentos

**Qué se ha hecho.** Se han cerrado 18 de las 20 notas `TODO` de `paper2_revised_v2`, en local y en Overleaf. Hay un apéndice nuevo con los detalles para reproducir el planificador, 14 referencias nuevas y un párrafo que explica qué significan los resultados para un viñedo. Las otras dos notas dependen de los autores: la licencia del código con su DOI, y la última comprobación de que nadie haya hecho esto antes.

**Un error encontrado.** La prueba con el vehículo «1,5 veces más rápido» no medía eso. La orden de velocidad está limitada a 0,83 m/s, así que el vehículo nunca fue más deprisa. Se ha quitado del paper y se ha marcado en la tabla del 17 de noviembre. La prueba a la mitad de velocidad sí es válida.

**Estadística más exigente.** Al hacer muchas comparaciones, alguna puede salir bien por azar. Se ha aplicado una corrección habitual para eso (Holm, sobre 86 comparaciones). Las conclusiones principales se mantienen. Dejan de ser concluyentes la ventaja del modelo del mundo sobre el planificador en campo con ruido de sensores (94,4 frente a 92,4 %) y sobre el planificador sin corrección en ladera (82,6 frente a 79,0 %).

**Lectura práctica.** De cada 100 giros posibles en terreno de campo, el modelo del mundo completa 91 o 92, deja 6 a medias y choca en 2 o 3. Lo que más limita es el ancho de la cabecera: con 5 o 6 m hay maniobra en el 91 % de los casos, y con 3 o 4 m, en el 58 %.

## 17 dic 2026 · Una revisión externa del paper encuentra fallos de verdad

**Qué se ha hecho.** Se ha contrastado una revisión externa del paper con el código y los datos, punto por punto. Lo que era cierto y no necesitaba experimentos está corregido en `paper2_revised_v2`, en local y en Overleaf (34 páginas).

**Lo que estaba mal.**
- **Se contaba dos veces la misma mejora.** Se decía que juntar tres modelos aporta 4 puntos e imaginar el futuro otros 3. Son 4 puntos en total entre las dos cosas, más o menos a medias.
- **La regla de parar estaba incompleta.** Además de la votación de choque hay dos umbrales sobre la nota del giro. Actúan poco (11 de 1200 escenarios uno, y 6 como mucho el otro), pero hay que contarlo.
- **La política suelta de la comparación final es una semilla buena.** En el examen 1 completa el 68,6 %, y la media de las diez semillas es el 57,8 %.

**Lo más importante: el número de tramos.** Si solo se cuentan los giros hechos en cinco tramos o menos, la ventaja del modelo del mundo se reduce mucho:
- En el simulador propio gana el planificador (87,2 frente a 82,6 %).
- En campo, el planificador sin corrección empata con el modelo del mundo (85,0 y 84,1 %).
- En barro el modelo del mundo sigue ganando (87,6 frente a 80,7 %).

La razón es que al planificador se le pide evitar los giros de más de cinco tramos y al modelo del mundo no.

**Estadística rehecha.** Cada escenario cuenta ahora una sola vez aunque aparezca en dos condiciones. Las conclusiones no cambian, salvo una: en campo con ruido, la ventaja sobre el planificador sin corrección pasa a ser significativa (94,4 frente a 92,0 %, p = 0,04).

**Qué falta, y necesita experimentos.** Pasar las diez semillas de la política suelta por el examen final, repetir el conjunto de tres modelos con otras semillas, y entrenar PPO en MuJoCo con el mismo tiempo de conducción que el modelo del mundo.

## 17 dic 2026 · Experimento 39: lo que pedía la revisión externa, medido

**Qué se ha hecho.** Esta noche se lanzaron en el CESGA los experimentos que pedía la revisión externa, con las reglas y las predicciones fijadas antes en `experiments/39_revision/README.md`. Todo lo que ha salido ya está en el paper, también en Overleaf. Se ha procurado sustituir texto en vez de añadirlo: la política PPO nueva reemplaza a la antigua, y los conjuntos nuevos caben en una frase de las limitaciones.

**Diez semillas de la política suelta.** Completa de media entre el 45 y el 56 % de los giros posibles, según la condición, y sus semillas varían mucho (unos 10 puntos de desviación). La mejor no pasa del 66 % en ninguna condición. El modelo del mundo supera a las diez en las once condiciones. En el paper la política suelta pasa a contarse con la media de las diez.

**Un tercer rival: optimización de trayectorias.** Es un optimizador al estilo de las «bandas elásticas»: recibe lo mismo que MPPI y reoptimiza el giro cada medio segundo. Es algo mejor que MPPI, 3 a 5 puntos más en el simulador propio, en campo y en barro. Aun así, el modelo del mundo completa entre 11 y 19 puntos más en todas las condiciones, también si solo se cuentan los giros de cinco tramos o menos (8 a 13 puntos más). Además choca igual o menos. Falla como MPPI: casi siempre se queda parado sin encontrar un camino que le parezca seguro.

**PPO con el mismo tiempo de conducción.** Se afinó la política PPO en MuJoCo durante tanto tiempo como el modelo del mundo y con los mismos escenarios. Pasa del 56 al 68,5 % de giros completados, mediana de tres semillas. Mejora más de lo previsto (se esperaba menos de 10 puntos), pero sigue 20 puntos por debajo de un solo modelo con memoria (88,9 %). Entrenar más en MuJoCo ayuda, pero no explica por sí solo la ventaja del modelo del mundo.

**Dos conjuntos de tres modelos más.** Se entrenaron con otras semillas para ver cuánto depende el resultado de la suerte del entrenamiento. Se cumplen las tres predicciones: los dos superan al planificador en campo sin ruido y en las cuatro físicas no vistas, empatan con él en el simulador propio, y en campo se separan menos de 4 puntos. La sorpresa es que el conjunto del paper es el más prudente de los tres: completa menos giros que los otros dos, pero choca menos. Con la media de los tres, el modelo del mundo completa el 92 % de los giros en campo y entre el 82 y el 95 % en las físicas no vistas. Donde más se separan los conjuntos es en ladera (entre 8 y 9 puntos).

**Figura 3.** Se le dio más margen a la caja de la dinámica para que la flecha no se salga. Está en Overleaf.

**Un modelo del mundo que evita los giros largos (parte E).** Se entrenaron tres variantes a las que cada tramo a partir del quinto les cuesta puntos, y que saben cuántos tramos llevan. En el conjunto de desarrollo se eligió `t20`, en la que cada tramo de más cuesta 20 puntos (completar el giro vale 100). Después se confirmó una sola vez en un examen nuevo, `eval_set_v13`, con 1200 escenarios que nadie había mirado. Se cumplen las cuatro predicciones fijadas antes:

| Giros completados en cinco tramos o menos | `t20` | Planificador | Planificador sin corrección | Modelo del mundo anterior |
|---|---|---|---|---|
| Simulador propio | **88,6 %** | 87,0 % | 86,4 % | 82,8 % |
| MuJoCo, campo | **90,8 %** | 83,1 % | 85,5 % | 84,4 % |
| Física no vista | **78–93 %** | 64–85 % | 74–84 % | 73–88 % |

- **Se recupera la conclusión perdida.** Con cinco tramos o menos, el modelo del mundo ya no queda por debajo del planificador en el simulador propio, y gana en todo lo demás. En total completa lo mismo que el modelo anterior.
- **La pega:** en el simulador propio choca más, en el 3,8 % de los escenarios frente al 1,0 % del planificador y el 2,1 % del modelo anterior.
- **En el paper:** se ha sustituido la frase que decía que al modelo del mundo nunca se le pidió evitar los giros largos, y la frase equivalente de las conclusiones. Las tablas siguen con el examen anterior, como estaba fijado. El resumen no se ha tocado, porque ya está en 248 de las 250 palabras permitidas.

## 21 dic 2026 · El modelo final, con diez conjuntos, y el código preparado para publicarlo

**Diez conjuntos del modelo final.** En la reunión del 17 de diciembre se pidió media y desviación con el mismo número de repeticiones para todo lo que se aprende. Se entrenaron 21 modelos más de `t20`, hasta tener diez conjuntos de tres. Un fallo al reanudar hizo que siete conjuntos entrenaran algo más de lo previsto (entre 5,3 y 6,9 horas en vez de 5,3). Se decidió usarlos tal cual, porque solo sirven para medir la variación, y no salen mejores que los tres primeros.

- **Varían poco.** De un conjunto a otro, el porcentaje de giros completados cambia entre 1 y 2 puntos en casi todas las condiciones (3 y 4,5 en ladera). Una política suelta varía unos 10 puntos.
- **Con la media se mantienen las conclusiones:** el modelo del mundo supera al planificador en todas las físicas de MuJoCo y choca casi la mitad, y queda unos 2 puntos por debajo en el simulador propio, que es el modelo exacto del planificador.
- **En el paper:** la tabla final da media ± desviación del modelo del mundo y de F_pert, y un apéndice da cada conjunto. Se resolvieron los comentarios en rojo de los coautores y todas las tablas tienen el mismo tamaño de letra.

**El código, listo para Zenodo.** Para que la revista pueda citar el código con un DOI, se ha preparado una versión publicable en la rama `zenodo`:

- **Todo en inglés:** comentarios, nombres de funciones y variables, archivos y carpetas, también los resultados guardados en el repositorio y las tareas del clúster.
- **Las cifras no cambian.** Los scripts traducidos dan exactamente los mismos números del paper que los originales (se comprobaron todos, unos 1400 por examen).
- **Los resultados antiguos siguen sirviendo.** Los modelos guardados se cargan sin cambios, y un script (`scripts/migrate_legacy_runs.py`) pasa a los nombres nuevos las carpetas de resultados que se guardaron con nombres en español.
- **Nuevo README** que relaciona cada sección del paper con su código, y archivos de licencia y de cita.
- **Pendiente:** confirmar la licencia con los coautores (se ha puesto MIT de forma provisional), guardar en git y crear la versión en GitHub, que es lo que genera el DOI en Zenodo.
