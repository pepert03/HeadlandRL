# 03 · Identificación activa: aprender a "sondear" el vehículo

**Problema.** En RMA, la política del profesor siempre conoce los parámetros reales, así que nunca aprende a provocar situaciones que los revelen. Algunos parámetros solo se manifiestan en eventos: el giro máximo, al saturar el volante; el retardo de marcha, al cambiarla.

## 1. Sondas de identificabilidad (`sondas.py`)

Recoge episodios con la política del alumno y entrena una regresión ridge por parámetro dinámico desde el latente del codificador. La compara con una sonda sobre el historial crudo. Mide el **R² en función del tiempo dentro del episodio** y antes o después del primer cambio de marcha y de la primera saturación del volante.

```bash
uv run python experiments/03_identificacion_activa/sondas.py \
    --student runs/F/seed_0/student_best.pt --episodes 400
```

Responde: ¿qué parámetros son identificables, y cuándo?

## 2. Recompensa por sondear y A-RMA (`entrenar_sondeo.py`)

Reajusta la política de E con PPO, pero viendo la **estimación del alumno** (congelado) en lugar de los parámetros reales. Es A-RMA. Con `--bonus w > 0` suma una recompensa por **reducir el error de estimación** de la dinámica: `w · (error_{t−1} − error_t)`. Usa las etiquetas del simulador solo durante el entrenamiento, así que la política aprende a moverse de forma que se identifique antes.

```bash
# A-RMA (sin bonus)
uv run python experiments/03_identificacion_activa/entrenar_sondeo.py \
    --student runs/F/seed_0/student_best.pt --bonus 0 --steps 2000000 --out runs/F_arma/seed_0
# con recompensa de sondeo
uv run python experiments/03_identificacion_activa/entrenar_sondeo.py \
    --student runs/F/seed_0/student_best.pt --bonus 20 --steps 2000000 --out runs/F_sondeo/seed_0
```

El resultado es un `student.pt` cuyo profesor es la política reajustada. Se examina igual que F:

```bash
uv run python scripts/evaluate_regimes.py --model runs/F_arma/seed_0/student.pt --config configs/train_F.yaml
```

## Resultado que se busca

- Curvas de R² frente al tiempo: con sondeo, el R² del giro máximo y de los retardos sube antes.
- Mejor éxito en los vehículos difíciles (radio de giro grande) sin perder tiempo de maniobra.
