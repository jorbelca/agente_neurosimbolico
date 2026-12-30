# Motor de exploración autónoma · v0.1.0

Motor local de bandits con acciones discretas y recompensa binaria. Esta versión permite evaluar políticas sobre tres simulaciones. No consulta fuentes externas ni entrena redes neuronales.

## Uso

Python 3.10 o posterior, solo biblioteca estándar. Ejecución de referencia con Python 3.15.3. Desde la raíz del repositorio:

```sh
python3 -m unittest -v
python3 benchmark.py
```

El segundo comando sustituye results.csv y muestra medias e intervalos del 95 % para recompensa, regret, porcentaje óptimo global y final, seguidos del número de adaptaciones y su demora media. Un guion indica ausencia de observaciones. El tiempo de adaptación solo aplica al cambio abrupto.

## Integrar otro dominio

En engine.py, step(policy, execute) selecciona un índice, llama a execute(índice) y actualiza la política con el resultado 0 o 1. La política solo conoce sus elecciones y recompensas. El dominio define qué significa éxito. Mantén fijo el orden de las acciones durante una misión y separa el estado de cada misión.

```python
from engine import Policy, step

policy = Policy("thompson", 3, seed=7)
for _ in range(100):
    action, reward = step(policy, lambda i: int(i == 2))
print(policy.n)
```

Para running, cada índice podría corresponder a una estrategia de consulta y el éxito a encontrar al menos un estudio nuevo con evidencia verificable. Habría que implementar búsqueda, deduplicación y validación.

## Guardar y continuar una simulación

```python
from engine import Simulation

sim = Simulation("depletion", "ucb1", seed=42)
sim.run(2500)
sim.save("session.local.json")
sim = Simulation.load("session.local.json")
sim.run(2500)
print(sim.policy.wins, sim.regret)
```

Usa archivos propios y la misma versión de Python. El guardado JSON incluye contadores, historial reciente, probabilidades y generadores aleatorios. Es específico del simulador. La prueba de reinicio compara el estado final completo en las nueve combinaciones.

## Diseño experimental

Se ejecutan 100 semillas (0–99) por combinación, 5.000 decisiones por semilla. Cada brazo tiene un flujo aleatorio propio compartido por semilla entre políticas. La selección usa otro generador. En escenarios dinámicos las probabilidades pueden diferir según la trayectoria. Cada ejecución comienza sin aprendizaje previo.

- **Random** elige uniformemente.
- **UCB1** prueba cada brazo una vez y maximiza media + √(2 ln(t)/n), con t decisiones previas y n usos del brazo.
- **Thompson** extrae una muestra Beta(1 + éxitos, 1 + fracasos) por brazo y elige la mayor.

Las probabilidades iniciales de A a F son (0.10, 0.25, 0.40, 0.55, 0.75, 0.90).

- **stationary** mantiene esas probabilidades.
- **non_stationary** cambia a (0.95, 0.60, 0.40, 0.30, 0.20, 0.05) tras 2.000 decisiones.
- **depletion** usa pᵢ(n) = pᵢ(0) exp(−λᵢ n) tras n usos de ese brazo. Las tasas elegidas para el ensayo son (0.0001, 0.0002, 0.0004, 0.0008, 0.0015, 0.003).

## Resultados de referencia

Medias de 100 ejecuciones. Los márgenes son intervalos de confianza aproximados del 95 % para la media, calculados con t de Student (99 grados de libertad). La recompensa cuenta éxitos. El pseudorregret suma la diferencia entre la mayor probabilidad disponible antes de cada acción y la elegida. Óptimo mide el porcentaje de decisiones que eligieron esa mayor probabilidad.

| Entorno | Política | Recompensa | Pseudorregret | Óptimo % | Últimas 500 % |
|---|---|---:|---:|---:|---:|
| Estable | Random | 2457.90 ± 7.27 | 2041.71 ± 4.01 | 16.64 | 16.59 |
| Estable | UCB1 | 4342.39 ± 5.53 | 157.14 ± 3.22 | 88.51 | 95.52 |
| Estable | Thompson | 4480.13 ± 5.01 | 21.58 ± 1.47 | 98.53 | 99.79 |
| Cambio | Random | 2235.38 ± 7.00 | 2416.22 ± 4.11 | 16.72 | 16.83 |
| Cambio | UCB1 | 4495.12 ± 5.46 | 153.70 ± 4.69 | 90.95 | 99.62 |
| Cambio | Thompson | 4106.29 ± 30.89 | 543.13 ± 30.15 | 86.81 | 100.00 |
| Agotamiento | Random | 1522.34 ± 5.93 | 764.76 ± 4.83 | 16.70 | 16.72 |
| Agotamiento | UCB1 | 1595.30 ± 7.06 | 405.71 ± 6.06 | 29.71 | 31.50 |
| Agotamiento | Thompson | 1575.87 ± 7.82 | 500.04 ± 14.23 | 33.00 | 45.99 |

En el cambio, la demora se mide al cierre del primer bloque no solapado de 100 decisiones posteriores al cambio con al menos 80 elecciones del nuevo óptimo. UCB1 tardó 178 decisiones de media y Thompson 733. Ambos llegaron en 100/100 ensayos. Random en 0/100. El CSV deja delay vacío cuando no se alcanza el umbral o no aplica.

Con agotamiento, cada política modifica sus futuras oportunidades. El pseudorregret usa el mejor brazo inmediato de su propia trayectoria. Para comparar políticas en ese entorno prioriza la recompensa acumulada. Estos resultados no demuestran transferencia a documentos reales.

## Git

main conserva la base inicial. La primera entrega está en version/0.1.0. Crea cada rama version/X.Y.Z desde la última versión validada. Ejecuta las pruebas y actualiza resultados y documentación antes de cerrar cada versión.
