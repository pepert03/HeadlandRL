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
