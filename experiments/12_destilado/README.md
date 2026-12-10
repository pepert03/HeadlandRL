# 12 · Destilar el planificador en una sola red

**Idea.** El mejor modelo (experimento 10) decide imaginando: cada medio segundo simula la maniobra con 70 políticas y elige. Funciona, pero necesita las 70 políticas, un simulador interno y unos 460 ms por decisión. Aquí una sola red aprende a imitar lo que decide ese planificador. Es la idea 3 que quedó pendiente el 11 de noviembre, y lo que hace AlphaZero: el planificador mejora a las políticas, y una red aprende del planificador.

**Qué se gana si sale bien.** Una política que cabe en cualquier ordenador de a bordo (una red pequeña más el filtro que identifica el vehículo) y que no necesita la reserva. Las etiquetas las genera el propio sistema: no hace falta ningún dato anotado.

## Cómo funciona

1. **El experto** es el planificador de la quinta ronda (`recup_atras`: 70 políticas, filtro de partículas y retroceder para reintentar).
2. **La red** recibe lo mismo que una política de la reserva, 19 números:
   - la observación del vehículo (12);
   - la geometría del viñedo, del mapa (3);
   - el vehículo que identifica el filtro (4).

   Y aprende la acción que el experto enviaría. Por defecto tiene dos capas de 256 neuronas; con `--arch 64,64` es idéntica a las de la reserva y se podría añadir a ella.
3. **DAgger** (`destilar.sh`):
   - Iteración 0: conduce el experto y la red aprende a copiarlo.
   - Iteraciones siguientes: **conduce la red**, con el experto "en la sombra". El experto sigue planificando desde donde esté el vehículo y dice qué haría él, pero se ejecuta lo que decide la red. Así la red ve las situaciones a las que llegan sus propios errores y aprende a salir de ellas.
   - Cada red se entrena con todos los datos acumulados.
4. **Al conducir sola** (`destilado.py`): en cada paso, el filtro identifica el vehículo y la red decide. No se imagina nada.

## Datos y validación

- **Recogida:** solo escenarios de la biblioteca de entrenamiento, sin los 400 de calibración (`data/eval/selector_lib_v1.json`). La dinámica no modelada de cada episodio se sortea entre los niveles 0, 0,5 y 1.
- **Validación de cada iteración:** la red sola en esos 400 escenarios de calibración, nivel 0,5. Referencias en ese mismo conjunto: F_pert completa el 70,2 % y el planificador el 92,8 %.
- **Examen:** solo al final, en `eval_set_v2` y dentro del examen de robustez (experimento 11).

## Criterio (fijado el 17 de noviembre, antes de entrenar)

En los 400 escenarios de calibración, nivel 0,5:

- **Merece la pena** si la red sola supera a F_pert, la mejor política sola, por al menos 10 puntos.
- **Sustituye al planificador** si además queda a menos de 5 puntos de él con no más del doble de choques.
- En cualquier caso se mide el tiempo por paso, que es su razón de ser.

Si no llega, se informa como resultado negativo y se anota qué faltó (datos, tamaño de la red o que la red necesite memoria).

## Uso

```bash
bash experiments/12_destilado/destilar.sh piloto 3 600 12
```

```bash
uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 --model "destilado:runs/destilado/piloto/iter_2/best_model.zip"
```

En el CESGA: `sbatch --export=ALL,NOMBRE=d256 cluster/destilado.sbatch` (4 iteraciones de 1500 episodios).

## Riesgos conocidos

- **La red no tiene memoria.** El planificador sí: recuerda qué política eligió y cuánto le queda de una maniobra de marcha atrás. En un mismo estado puede haber dos acciones "correctas" según lo que viniera haciendo, y la red aprendería la media. Si se ve, el siguiente paso es darle el historial.
- **Ampliar la red ya salió mal con PPO** (E_pert_grande, 9 de noviembre). Aquí el aprendizaje es supervisado, que suele tolerarlo mejor, pero por eso se puede probar también con 64,64.
- **El piloto en local usa pocos datos** (600 episodios por iteración). La versión completa es la del CESGA.

## Segunda parte: red con memoria (17 nov, fijado antes de entrenar)

Las cuatro rondas extra no mejoraron a la red sin memoria (se queda en el 81–82 % en calibración), así que no le faltan datos. Casi todos sus fallos son quedarse parada. La hipótesis es que le falta lo que el planificador sí tiene: saber qué estaba haciendo.

`memoria.py` añade dos cosas:
- **Historial:** la red ve los últimos 32 pasos (lo observado y la orden ejecutada), resumidos por el mismo codificador convolucional del alumno del paso F.
- **Objetivo auxiliar:** además de la orden, aprende en qué estaba el planificador (siguiendo una política, parado o en una maniobra de recuperación).

Todo lo demás es igual: mismo experto, mismos escenarios, 4 rondas de 1.500 maniobras, validación en los 400 escenarios de calibración.

**Criterio:**
- **La memoria ayuda** si la red con memoria supera a la red sin memoria del mismo tamaño por al menos 3 puntos en calibración.
- **Sustituye al planificador** si queda a menos de 5 puntos de él (el mismo criterio de la primera parte).

```bash
sbatch --export=ALL,NOMBRE=m256,ARCH=256x256,MEM=1 cluster/destilado.sbatch
```
