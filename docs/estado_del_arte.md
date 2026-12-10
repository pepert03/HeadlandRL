# Estado del arte e ideas para el paso F

Síntesis de una revisión bibliográfica dirigida (noviembre de 2026) sobre adaptación en línea, aprendizaje autosupervisado (JEPA y afines) y RL para maniobras de vehículos tipo coche. Las afirmaciones proceden de las fuentes primarias (arXiv o actas). Las de preprints de 2026 solo se comprobaron en el resumen y van marcadas con †. Las afirmaciones de "no se ha encontrado" salen de búsquedas dirigidas, no de una revisión sistemática.

## 1. Conclusiones principales

1. **La geometría no se puede adaptar en línea; la dinámica sí.** Del historial propioceptivo se puede deducir cómo responde el vehículo, pero no el ancho de la cabecera ni la separación entre calles.
   - Pedir al alumno que estime la geometría es pedirle una diana irrealizable. ROA lo llama *realizability gap* [ROA]; Weihs et al. lo llaman *imitation gap* [Weihs21].
   - En el despliegue real la geometría sale del mapa GNSS del viñedo. Por eso F toma la geometría del mapa y solo estima la dinámica, y se evalúa además a ciegas.
2. **Medir antes cuánto se puede ganar.**
   - La diferencia entre el oráculo E con la información real y E con valores nominales acota lo que cualquier F puede aportar.
   - En un cuadrúpedo real, la aleatorización dinámica resultó a menudo innecesaria [Xie21].
   - Nuestro paso C apunta en la misma dirección: a ciegas maneja el 94 % de los vehículos.
3. **La variante fuerte y barata de F es RMA con E como profesor** [RMA]. La fase 2 es regresión supervisada (barata en CPU). La mejora natural después es reajustar la política con el estimador congelado (A-RMA) [A-RMA].
4. **JEPA:**
   - No se ha encontrado ningún módulo de adaptación JEPA o autopredictivo para vehículos tipo coche o agrícolas. Las piezas existen en otros dominios: CaDM, HIMLoco, SLR, SkyJEPA†.
   - En simulación se espera un rendimiento similar a RMA.
   - Su valor real está en que puede reajustarse con registros del Twizy **sin etiquetas**, cosa que RMA no puede hacer.
5. **El precedente de RL en cabeceras transfirió mal.** Pindl et al. [Pindl24] usaron PPO cinemático, solo hacia delante, y en un tractor real el agente "se sobreajustó al simulador". Modelar retardos y cambio de marcha (ya lo hacemos) y comparar con Hybrid A* más un seguidor de trayectoria, algo que ningún trabajo de RL en cabeceras reporta, son aportaciones claras.

## 2. Adaptación con profesor privilegiado

| Método | Idea | A favor | En contra | Encaje (SB3, CPU) |
|---|---|---|---|---|
| Profesor–alumno [Lee20], conducción [LbC] | Profesor RL con estado privilegiado; el alumno lo imita desde el historial (DAgger) | Transferencia robusta, sencillo | *Imitation gap* si el profesor usa información no deducible | Bueno: E ya existe |
| **RMA** [RMA] | Fase 1: política con z = f(parámetros). Fase 2: CNN 1D sobre ~50 pasos regresa z con los propios rollouts del alumno | Fase 2 muy barata | La política supone z exacta; A-RMA la reajusta con PPO y el estimador congelado [A-RMA] | **El mejor** |
| ROA [ROA] | Una sola fase; el latente del profesor se acerca a lo que el alumno puede predecir (λ creciente) | Resuelve el *realizability gap* | Pérdida a medida dentro de PPO | Medio |
| DreamWaQ [DreamWaQ], HIMLoco [HIM] | Crítico privilegiado y codificador del historial con objetivo autosupervisado (β-VAE / contraste) | Sin fase de profesor | Ajuste de hiperparámetros | Medio |
| SLR [SLR] | Sin información privilegiada: latente con modelo de transición y pérdida *triplet* | Sin etiquetas; en un Go2 real iguala a HIM | Colapso evitado solo con negativos | Medio |
| Crítico asimétrico [AAC], [Baisero22] | El crítico ve el estado real (mejor: historial + estado) | Menor varianza | Sesgo si el crítico solo ve el estado | **Barato** |
| UP-OSI [UP-OSI] / estimación clásica | Estimador explícito de parámetros más política universal | Interpretable | Parámetros identificables | **Barato** |
| Recurrente [Peng18], [Chen22] | LSTM con aleatorización = identificación implícita; la teoría dice que la memoria importa | Puede aprender a "sondear" | Más lento e inestable | Medio |
| Transformers [Rado24], meta-RL [PEARL, VariBAD] | Adaptación en contexto / creencia bayesiana | Exploración informativa | Escala de GPU | Malo |

**Observación propia:** en RMA la política de la fase 1 siempre ve los parámetros reales, así que nunca aprende a *sondear*. Algunos parámetros solo se manifiestan en eventos concretos, como el giro máximo, que solo se ve al saturar. Para esos, la estimación pasiva desde el historial tiene un límite.

## 3. Representaciones autosupervisadas

- **Familia JEPA:**
  - La propuesta de origen es predecir en el espacio latente, no en el de la entrada [LeCun22]; se aplicó después a imágenes y vídeo [I-JEPA, V-JEPA].
  - V-JEPA 2-AC [V-JEPA2] añade un predictor condicionado a acciones, entrenado con menos de 62 h de vídeo de robot sin etiquetas, y planifica con CEM. El concepto se puede trasladar a nuestro caso; la escala no.
  - PLDM [PLDM] y TD-JEPA [TD-JEPA] aprenden dinámica latente con anticolapso VICReg y objetivos multipaso.
- **RL autopredictivo:**
  - SPR [SPR] predice latentes futuros contra un codificador EMA (como BYOL).
  - Ni et al. [Ni24] dan guías aplicables:
    - empezar con pérdida ℓ2 y objetivo EMA (ZP);
    - usar codificadores con memoria si hay observabilidad parcial;
    - con observaciones limpias y de baja dimensión, predecir la observación (OP) funciona igual o mejor;
    - el entrenamiento conjunto iguala o supera al entrenamiento por fases.
  - Hay que vigilar el rango efectivo del latente para detectar colapso.
- **Lo más parecido a un "RMA sin etiquetas"** es CaDM [CaDM]: un codificador de contexto entrenado prediciendo estados hacia delante y hacia atrás, que condiciona MPC y PPO.
- **Adaptación en el despliegue sin etiquetas:**
  - PAD [PAD] actualiza el codificador solo con la pérdida autosupervisada, en un manipulador real.
  - SCOUT† y TEMPO† siguen la misma línea.
- **Vehículos con ruedas:**
  - AnyCar† [AnyCar]: dinámica con transformer y adaptación en contexto.
  - VertiEncoder [VertiEncoder]: representación cinodinámica para conducción fuera de carretera.
  - Dreamer se transfirió sin ajuste a un F1TENTH real [Brunnbauer22].

## 4. RL para maniobras tipo coche y agrícolas

- **Cabeceras:** Pindl et al. [Pindl24] usaron PPO con experto Dubins, solo hacia delante y a velocidad constante.
  - En simulación, el 100 % de los giros terminó a menos de 0,2 m.
  - En un tractor real (6 giros): 0,53 m de error medio y 12,6° de error final de orientación.
  - **No se ha encontrado RL de cabecera con marcha atrás, maniobras de varios tramos ni retardo de cambio de marcha.** Nuestro caso parece nuevo.
- **Aparcamiento y maniobras de varios tramos:**
  - HOPE [HOPE]: RL con curvas de Reeds-Shepp; más del 97 % de éxito y pruebas en vehículo real.
  - REAP† [REAP] es la advertencia más relevante: las recompensas densas de distancia hacían que el agente alternara marchas, y por eso usaron recompensas dispersas "ancla" y reportan el número de cambios de marcha. **Es justo lo que vimos en B con los "ajustes de aparcamiento".**
- **Sim-to-real tipo coche:**
  - TC-Driver [TC-Driver]: RL condicionado a la trayectoria de un planificador; transferencia sin ajuste a un F1TENTH con unas 10 veces menos choques. Es probablemente la arquitectura más transferible.
  - TSRL [TSRL]: aleatorizar los retardos y además observarlos.
  - Kendall et al. [Kendall19] hicieron RL a bordo de un Renault Twizy real (seguimiento de carril).
- **Suavidad:**
  - CAPS [CAPS]: regularización temporal y espacial; más del 90 % de suavidad en dron real.
  - Comparativa de métodos de suavidad [Christmann24].
  - gSDE [gSDE], que ya usamos.

## 5. Ideas para el proyecto

| # | Idea | Beneficio | Coste | Riesgo | Estado |
|---|---|---|---|---|---|
| 1 | **Geometría del mapa en F**; F solo estima la dinámica. Evaluación también a ciegas | Alto: quita la diana irrealizable | Bajo | Bajo | **Hecho** (`geometry_from_map`) |
| 2 | **Valor de la información:** E con parámetros reales frente a centro de rangos (solo vehículo / todo) | Alto: dice si F puede importar | Muy bajo | Ninguno | **Hecho** (`--mu-mode`) |
| 3 | **F estilo RMA**: E de profesor, historial de 32 pasos (orden y respuesta), DAgger | Alto si E ≫ D | Bajo | Bajo | **Hecho** (`train_F.yaml`) |
| 4 | **F-JEPA**: lo mismo más predicción latente condicionada a acciones (t → t+8) contra codificador EMA + VICReg | Medio en simulación; alto en el real | Medio | Colapso | **Hecho** (`train_F_jepa.yaml`) |
| 5 | **D con memoria**: PPO a ciegas con el mismo historial, sin profesor | Separa "memoria" de "arquitectura de adaptación" [Chen22] | Bajo | Bajo | **Hecho** (`train_D_hist.yaml`) |
| 6 | **A-RMA**: reajustar la política de E 1–2 M pasos con el estimador congelado y crítico asimétrico | Medio-alto | Bajo | Bajo | Siguiente |
| 7 | **Estimador clásico** (mínimos cuadrados recursivos / EKF sobre los retardos de primer orden) alimentando a E | Interpretable; puede igualar a RMA | Bajo | Bajo | Propuesto |
| 8 | **Perturbaciones que E no ve** (pendiente, deslizamiento en hierba, holgura de dirección, retardo dependiente de la velocidad): un latente autosupervisado puede captarlas y RMA no | Experimento clave para JEPA | Medio | Medio | **Hecho** (exp. 01): todos pierden ~10 puntos; el alumno no lo compensa porque E solo entiende 7 parámetros |
| 9 | **Reajuste sin etiquetas con registros del Twizy**: ajustar z o la última capa del codificador minimizando el error de predicción `cmd_vel → odometría`, fuera de línea y validado en simulación | Potencialmente alto | Medio | Alto | **Probado en simulación** (exp. 01): sin efecto con la arquitectura actual; requiere política condicionada al latente |
| 10 | **Cambios de marcha y suavidad**: coste por cambio + tiempo mínimo en cada marcha, CAPS; métricas de número de cambios, suavidad FFT y tirones | Alto para el real | Bajo | Sobresuavizar | Propuesto |
| 11 | **Comparadores**: Hybrid A* + seguidor (pure pursuit / MPC) con lógica de marcha; RL residual sobre el plan [TC-Driver] | Credibilidad de la tesis | Bajo-medio | Bajo | Propuesto |

**Escollo práctico para el despliegue:** comprobar cómo convierte el puente `cmd_vel` del Twizy la velocidad angular en ángulo de dirección cuando la velocidad es casi nula. Es justo donde ocurren los cambios de marcha, y la conversión puede quedar indefinida. En simulación hay que usar la misma conversión.

**Descartado con este presupuesto:** transformers en contexto, VariBAD/PEARL, DreamerV3/TD-MPC2 y V-JEPA 2-AC.

## 6. Segunda revisión (25 de noviembre de 2026): modelos del mundo, robustez y maniobras

Revisión para decidir la fase siguiente: un modelo más robusto y más general, basado en un modelo del mundo aprendido o, al menos, autosupervisado. La hicieron tres búsquedas dirigidas en paralelo. Las fuentes marcadas con † solo se comprobaron en un fragmento de búsqueda; el resto, en el resumen o el texto de la fuente primaria. No se ha releído cada fuente una a una. Las cifras son las que da cada artículo en sus propias condiciones, no comparables entre sí.

### 6.1 Modelos del mundo para control

- **Todos planifican muy corto y dejan el largo plazo a un valor aprendido.**
  - TD-MPC2 [TDMPC2]: 104 tareas con un solo ajuste, casi todas desde estado. MPPI de **3 pasos**, 512 muestras (24 las propone la política) y un valor aprendido al final. 5 M de parámetros.
  - BMPC [BMPC]: la política imita al planificador y el planificador parte de la política. Resuelve 7 tareas difíciles en 90 000 pasos en vez de 360 000.
  - DreamerV3 [DreamerV3]: la política se entrena imaginando 16 pasos, con un crítico. 150 tareas con un solo ajuste; 12–400 M de parámetros y una GPU A100 por entrenamiento.
  - EfficientZero V2 [EZV2]: búsqueda en árbol con 32 simulaciones por decisión.
  - Dreamer 4 [Dreamer4]: 2 000 M de parámetros y solo imagen. Fuera de alcance.
- **Consecuencia para el experimento 04:** nuestro MPPI miraba 2 s sin valor aprendido ni política que propusiera. Que no completara ninguna maniobra era lo esperable y no dice nada de estos métodos.
- **Gradientes a través del modelo.** PWM [PWM] entrena una política en menos de 10 minutos por tarea derivando a través de un modelo aprendido, y un modelo aprendido da gradientes más suaves que el simulador real. Nuestro simulador (bicicleta con retardos) se puede escribir derivable; la dificultad abierta es el cambio de marcha, que es discreto.

### 6.2 JEPA para planificar

- **Solo un trabajo planifica con JEPA desde pocas variables:** PLDM [PLDM], en un laberinto con 29 números de entrada. Evita el colapso con VICReg, suavidad temporal y dinámica inversa. Generaliza mejor que el resto a laberintos nuevos, pero es unas 4 veces más lento que un método sin modelo.
- **Los demás trabajan con imagen y a corto plazo.**
  - V-JEPA 2-AC [V-JEPA2]: 65–80 % en coger y dejar objetos, solo con subobjetivos dados a mano; 16 s por acción.
  - DINO-WM [DINO-WM]: 53 s por plan.
  - LeWorldModel [LeWM]: planifica 5 pasos; sus autores dicen que "la planificación sigue limitada a horizontes cortos" y que su regularizador (SIGReg, de LeJEPA† [LeJEPA]) sufre cuando los datos tienen pocas dimensiones reales, que es nuestro caso.
  - JEPA-WMs [JEPA-WMs]: lo mejor es CEM con distancia L2; añadir propiocepción siempre ayuda.
- **La jerarquía es lo que alarga el horizonte.** HWM [HWM]: 70 % frente a 0 % del modelo plano en un robot real. H-JEPA [H-JEPA]: de 18 % a 73 % en un laberinto visual con tres niveles.
- **Consecuencia:** con 12 números limpios de entrada, predecir en un espacio latente no da ventaja sobre predecir el movimiento (ya lo decía [Ni24]). JEPA tiene sentido cuando la entrada sea grande (una rejilla de obstáculos, un LiDAR) y con dos escalas de tiempo.

### 6.3 Dinámica aprendida de vehículos y adaptación

- **AnyCar** [AnyCar]: un transformer que deduce la dinámica del historial, con unos 100 M de muestras de 4 simuladores y MPPI a 50 Hz. Solo seguimiento hacia delante, sin marcha atrás.
- **OptCar** [OptCar]: adapta el modelo con 5 minutos de datos reales por terreno.
- **Verti-WM** [Verti-WM]: física más red aprendida; las políticas entrenadas dentro de él llegan al 80 % en real, frente al 40 %.
- **SimDist** [SimDist]: en el vehículo real adapta solo la dinámica latente. **ASAP**† [ASAP]: aprende una corrección de la orden.
- **Contexto en el modelo:** cRSSM† [cRSSM] (contexto dado) y DALI [DALI] (contexto deducido).
- **Incertidumbre para parar a tiempo:** UNISafe [UNISafe] calibra el desacuerdo de varios modelos con predicción conforme.
- **Lo más parecido a nuestro mejor modelo:** PRMPPI [PRMPPI], filtro de partículas + MPPI + comprobación conforme + trayectoria de reserva. No usa políticas aprendidas.
- **Sim-a-real en maquinaria:** Wiberg et al. [Wiberg] (máquina forestal: identificación, aleatorización, retardos y penalización de la orden; el real rinde como el simulador).

### 6.4 Poblaciones de políticas, búsqueda y destilado

- **El principio no es nuevo:** rollout con varias políticas base [Bertsekas], MPDM [MPDM] (políticas hechas a mano en un simulador analítico), Biased-MPPI [BiasedMPPI] (controladores auxiliares como propuestas) y la mejora generalizada de políticas [GPI].
- **Por qué funciona:** generalizar a escenarios no vistos convierte el problema en uno con información parcial, donde lo óptimo es adaptarse o combinar varias políticas [Ghosh21]. Explica que la unión de 10 repeticiones llegue al 85 %.
- **Diseñar la población en vez de sortear semillas:** calidad-diversidad [DCG-ME] (un archivo de políticas distintas, destilado después en una sola red que recibe "qué estilo quiero"); entrenar políticas nuevas justo en los casos donde fallan todas [PMCP]; líderes y seguidores en PPO masivo [SAPG].
- **Destilar un planificador con varias soluciones posibles:**
  - que la red dé un trozo de varias órdenes seguidas [ACT] o use difusión [DiffPolicy, AMPC-dif] (mejor que la regresión con expertos multimodales);
  - iterar: la red vuelve al planificador como política base [BMPC, GPC];
  - hacer al experto imitable y entrenar profesor y alumno juntos [GPO, SITT];
  - RAPTOR [RAPTOR]: 1 000 profesores destilados en una red recurrente de 2 084 parámetros que vuela 10 drones distintos.

### 6.5 Entrenar bien con PPO

- Al ensanchar la red 2–16 veces sin tocar nada más, PPO "se degrada gravemente"; bajar el paso de aprendizaje con la anchura lo arregla en parte [CHAIN]. Es lo que pasó con E_pert_grande.
- Las repeticiones que salen mal vienen de inestabilidad y se corrigen normalizando [Bjorck22, Moalla24]; la normalización por capas reduce la variación entre repeticiones† [Tanaka26].
- PPO deja de mejorar al pasar de 128 a 24 576 simuladores a la vez si no se cambia nada más [SAPG]: más datos por sí solos no bastan.
- Informar resultados con la media intercuartílica e intervalos por remuestreo [rliable].

### 6.6 Cabeceras y maniobras tipo coche

- **Planificación clásica en cabeceras, con vehículo real:**
  - Wei et al. [Wei25]: Hybrid A* + optimización; 15/16 y 16/16 huertos en simulación con tractor y aperos (OBCA: 14/16 y 11/16); 1,3–2,1 s de cálculo; robot real en 2 escenarios.
  - Peng et al. [Peng24]: optimización con aperos y marcha atrás; robot real en viñedo.
  - Soitinaho et al. [Soitinaho26]: Hybrid A* a 118 ms de media, en tractores reales durante una operación completa.
  - Mier et al. [Mier]: giros con marcha atrás de curvatura continua (coautor del CSIC-CAR).
- **RL en cabeceras:** Pindl [Pindl24] sigue siendo el único con tractor real: 6 giros, error de 0,53 m y 12,6°. No se ha encontrado continuación.
- **No se ha encontrado ningún artículo con tasa de éxito sobre muchos giros reales de varios tramos.**
- **Sistemas comerciales**†: John Deere, Fendt (giros en U, Y y K, los dos últimos con marcha atrás), Case IH / New Holland y Trimble automatizan el giro; el giro en U hacia delante es lo habitual.
- **Aparcamiento con RL** (el problema más parecido con benchmark público):
  - HOPE [HOPE]: 97,5–98 % en los conjuntos más difíciles de Tactics2D y DLP; Hybrid A*, 16,8 % y 85,6 %.
  - ParkBench [ParkBench]: 51 escenarios públicos; PPO con currículo y trozos de órdenes, 92,2 %; Hybrid A*, 47,1 %.
  - En coche real: 49 de 60 [RL-OGM]; 55–85 % [REAP], que señala el error de la dinámica como la mayor pérdida al pasar al real.
- **Cambio de calle con percepción:** todo lo encontrado usa robots que giran sobre sí mismos [Bertoglio23, deSilva23]; 55,5 % de éxito real en el mejor caso.
- **Líneas base que un revisor esperaría:** Smac Hybrid-A* + MPPI de Nav2 (el destino del grupo; admite marcha atrás, no compensa retardos), y Hybrid A* + optimización [OBCA, Wei25] + seguimiento MPC con el retardo como estado.

### 6.7 Qué parece nuevo y qué no

| | |
|---|---|
| **No es nuevo** | PPO para cabeceras; RL que duplica a Hybrid A*; políticas como propuestas de un MPC por muestreo; identificar en marcha y condicionar la política; el rollout como principio |
| **No se ha encontrado** | Cambio de calle aprendido con marcha atrás y retardo de cambio de marcha; elegir entre decenas de políticas aprendidas simulándolas en un modelo identificado en marcha; modelo del mundo aprendido para maniobras de 20–50 s con cambio de marcha; búsqueda sobre una reserva de políticas dentro de un modelo aprendido; destilar un planificador que cambia de política en una sola red recurrente |
| **Puntos débiles frente a lo publicado** | Solo simulación (todos los trabajos clásicos comparables muestran un vehículo real); dinámica "desconocida" escrita por nosotros; línea base clásica (43–66 %) floja al lado de 15–16 de 16; sin giro en bombilla, que los sistemas comerciales hacen por defecto |

## Referencias

† = preprint de 2026 comprobado solo a nivel de resumen.

- [Lee20] Lee et al., Science Robotics 2020, arXiv:2010.11251 · [LbC] Chen et al., CoRL 2019, arXiv:1912.12294
- [RMA] Kumar et al., RSS 2021, arXiv:2107.04034 · [A-RMA] Kumar et al., IROS 2022, arXiv:2205.15299
- [ROA] Fu, Cheng, Pathak, CoRL 2022, arXiv:2210.10044 · [DreamWaQ] Nahrendra et al., ICRA 2023, arXiv:2301.10602
- [HIM] Long et al., ICLR 2024, arXiv:2312.11460 · [SLR] Chen et al., CoRL 2024, arXiv:2406.04835
- [AAC] Pinto et al., RSS 2018, arXiv:1710.06542 · [Baisero22] Baisero, Amato, AAMAS 2022, arXiv:2105.11674
- [Weihs21] Weihs et al., NeurIPS 2021, arXiv:2007.12173 · [UP-OSI] Yu et al., RSS 2017, arXiv:1702.02453
- [Peng18] Peng et al., ICRA 2018, arXiv:1710.06537 · [Chen22] Chen et al., ICLR 2022, arXiv:2110.03239
- [Xie21] Xie et al., ICRA 2021, arXiv:2011.02404 · [Rado24] Radosavovic et al., Science Robotics 2024, arXiv:2303.03381
- [PEARL] Rakelly et al., ICML 2019, arXiv:1903.08254 · [VariBAD] Zintgraf et al., ICLR 2020, arXiv:1910.08348
- [LeCun22] LeCun, *A Path Towards Autonomous Machine Intelligence*, 2022 · [I-JEPA] Assran et al., CVPR 2023, arXiv:2301.08243
- [V-JEPA] Bardes et al., TMLR 2024, arXiv:2404.08471 · [V-JEPA2] Assran et al., 2025, arXiv:2506.09985
- [PLDM] Sobal et al., NeurIPS 2025, arXiv:2502.14819 · [TD-JEPA] Bagatella et al., ICLR 2026, arXiv:2510.00739
- [SPR] Schwarzer et al., ICLR 2021, arXiv:2007.05929 · [Ni24] Ni et al., ICLR 2024, arXiv:2401.08898
- [VICReg] Bardes et al., ICLR 2022, arXiv:2105.04906 · [CaDM] Lee et al., ICML 2020, arXiv:2005.06800
- [PAD] Hansen et al., ICLR 2021, arXiv:2007.04309 · [Brunnbauer22] ICRA 2022, arXiv:2103.04909
- [AnyCar]† Xiao et al., arXiv:2409.15783 · [VertiEncoder] Nazeri et al., arXiv:2409.11570
- [SkyJEPA]† arXiv:2606.23444 · [SCOUT]† arXiv:2609.36107 · [TEMPO]† arXiv:2610.20318
- [Pindl24] Pindl et al., ICINCO 2024, doi:10.5220/0012944700003822 · [HOPE] Jiang et al., IEEE T-ITS, arXiv:2405.20579
- [REAP]† Li et al., arXiv:2605.08713 · [TC-Driver] Ghignone et al., Field Robotics 2023, arXiv:2205.09370
- [TSRL] Sandha et al., CoRL 2020 (PMLR 155) · [Kendall19] Kendall et al., ICRA 2019, arXiv:1807.00412
- [CAPS] Mysore et al., ICRA 2021, arXiv:2012.06644 · [Christmann24] IROS 2024, arXiv:2410.16632 · [gSDE] Raffin et al., CoRL 2021, arXiv:2005.05719

### Segunda revisión (25 de noviembre de 2026)

† = comprobado solo en un fragmento de búsqueda.

- [TDMPC2] Hansen et al., ICLR 2024, arXiv:2310.16828 · [BMPC] Wang et al., ICLR 2025, arXiv:2503.18871 · [GPC] Kurtz et al., arXiv:2502.13406
- [DreamerV3] Hafner et al., Nature 640 (2025), arXiv:2301.04104 · [Dreamer4] Hafner et al., arXiv:2509.24527 · [EZV2] Wang et al., ICML 2024, arXiv:2403.00564
- [PWM] Georgiev et al., ICLR 2025, arXiv:2407.02466
- [DINO-WM] Zhou et al., ICML 2025, arXiv:2411.04983 · [JEPA-WMs] Terver et al., arXiv:2512.24497 · [LeWM] Maes et al., NeurIPS 2026, arXiv:2603.19312 · [LeJEPA]† Balestriero y LeCun, arXiv:2511.08544
- [HWM] Zhang et al., CoRL 2026, arXiv:2604.03208 · [H-JEPA] Zhang et al., arXiv:2610.06805
- [OptCar] Rana et al., CoRL 2026, arXiv:2607.13319 · [Verti-WM] arXiv:2609.23118 · [SimDist] RSS 2026, arXiv:2603.15759 · [ASAP]† He et al., RSS 2025, arXiv:2502.01143
- [cRSSM]† RLC 2024, arXiv:2403.10967 · [DALI] NeurIPS 2025, arXiv:2508.20294 · [UNISafe] Seo et al., CoRL 2025, arXiv:2505.00779 · [PRMPPI] Vahs et al., arXiv:2601.02948
- [Wiberg] Wiberg et al., arXiv:2306.11171
- [Bertsekas] *Lessons from AlphaZero*, arXiv:2108.10315 · [MPDM] Cunningham et al., ICRA 2015 · [BiasedMPPI] Trevisan y Alonso-Mora, RA-L 2024, arXiv:2401.09241 · [GPI] Barreto et al., NeurIPS 2017, arXiv:1606.05312
- [Ghosh21] Ghosh et al., NeurIPS 2021, arXiv:2107.06277 · [DCG-ME] Faldor et al., arXiv:2303.03832 · [PMCP] Luo et al., ICCV 2023, arXiv:2305.06456 · [SAPG] Singla et al., ICML 2024, arXiv:2407.20230
- [ACT] Zhao et al., arXiv:2304.13705 · [DiffPolicy] Chi et al., arXiv:2303.04137 · [AMPC-dif] Marquez Julbe et al., arXiv:2504.04603
- [GPO] Li et al., ICLR 2026, arXiv:2505.15418 · [SITT] Messikommer et al., ICLR 2025, arXiv:2412.09149 · [RAPTOR] Eschmann et al., arXiv:2509.11481
- [CHAIN] Tang et al., NeurIPS 2024, arXiv:2409.04792 · [Bjorck22] ICLR 2022, arXiv:2110.11222 · [Moalla24] NeurIPS 2024, arXiv:2405.00662 · [Tanaka26]† arXiv:2606.06746 · [rliable] Agarwal et al., NeurIPS 2021, arXiv:2108.13264
- [Wei25] Wei et al., RA-L 10(3), 2025, arXiv:2501.10636 · [Peng24] Peng et al., J. Field Robotics 41(6), 2024, arXiv:2308.01117 · [Soitinaho26] Smart Agric. Technol. 14:102324, 2026 · [Mier] Mier et al., J. Field Robotics, doi:10.1002/rob.22489
- [ParkBench] arXiv:2601.22545 · [RL-OGM] arXiv:2502.18846 · [OBCA]† Zhang, Liniger y Borrelli, IEEE TCST 2021, arXiv:1711.03449
- [Bertoglio23] arXiv:2307.03080 · [deSilva23] arXiv:2309.11989
