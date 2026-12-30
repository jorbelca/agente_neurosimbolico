# Motor de exploración autónoma

**v0.1.0** · Python 3.10+ · Biblioteca estándar · Ejecución local

Tienes 5.000 oportunidades para elegir entre seis acciones. Cada vez que eliges una, descubres si ha funcionado. Las otras cinco quedan sin observar. **¿Cuándo conviene repetir la mejor opción conocida y cuándo merece la pena probar otra?**

Este proyecto permite experimentar con esa decisión, conocida como el problema del *multi-armed bandit*. Cada acción es un **brazo**. La **política** decide qué brazo probar. El **entorno** devuelve un éxito (1) o un fracaso (0).

[Ver cómo aprende](#una-ejecución-paso-a-paso) · [Ejecutar el motor](#uso) · [Comparar resultados](#resultados-de-referencia) · [Adaptar a otro dominio](#integrar-otro-dominio)

## Una ejecución paso a paso

En el entorno estable, F tiene un 90 % de probabilidad de éxito y E un 75 %. El simulador lo sabe. La política Thompson Sampling empieza sin esa información.

Estas son las **selecciones acumuladas** de una ejecución con semilla 42. Las dos últimas columnas distinguen qué eligió el agente de cuántas veces obtuvo recompensa.

| Decisiones | A | B | C | D | E | F | Éxitos totales |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 2 | 0 | 2 | 1 | 2 | **3** | 5 |
| 100 | 3 | 4 | 6 | 2 | **55** | 30 | 70 |
| 1.000 | 3 | 6 | 6 | 7 | 81 | **897** | 863 |
| 5.000 | 4 | 7 | 6 | 8 | 84 | **4.891** | 4.458 |

A las 100 decisiones, E es la favorita. En las 900 siguientes, el agente elige F **867 veces**. Seguir explorando le permitió corregir su primera preferencia. Para saber si ese comportamiento se repite, el benchmark compara 100 semillas por combinación.

<details>
<summary>Reproducir esta trayectoria desde la raíz del proyecto</summary>

```python
from engine import Simulation

sim = Simulation("stationary", "thompson", seed=42)
for total in (10, 100, 1000, 5000):
    sim.run(total - sim.t)
    print(total, sim.policy.n, sum(sim.policy.wins))
```

</details>

## Cómo funciona una decisión

```mermaid
flowchart LR
    A["Política"] -->|"Elige un índice"| B["Entorno"]
    B -->|"Devuelve 0 o 1"| C["Actualizar intentos y éxitos"]
    C -->|"Siguiente decisión"| A
    B -.-> D["Evaluador del simulador"]
    D -.-> E["Métricas del experimento"]
```

La función [`step`](engine.py) conecta una política con cualquier función que acepte un índice y devuelva una recompensa binaria. El evaluador conoce las probabilidades ocultas para medir la calidad de la elección. La política solo recibe el resultado de la acción elegida.

Por ejemplo, elegir F con probabilidad 0,90 puede producir un fracaso. En ese caso la recompensa es 0, pero el coste esperado de elegir F frente a la mejor alternativa disponible es también 0. **Una buena decisión puede tener un mal resultado.**

### Tres formas de elegir

| Política | Cómo decide | Qué permite comprobar |
|---|---|---|
| Random | Sortea una acción con igual probabilidad en cada paso. | Cuánto ganaríamos sin aprovechar la experiencia. |
| UCB1 | Suma a la tasa de éxito una bonificación que crece cuando una acción queda poco explorada. | Si merece la pena volver a probar opciones poco observadas. |
| Thompson Sampling | Sortea una tasa de éxito plausible por acción según su historial y elige la mayor. | Si la incertidumbre disponible basta para guiar la exploración. |

### Tres formas de cambiar el entorno

```mermaid
flowchart TD
    Q{"¿Qué cambia la probabilidad de éxito?"}
    Q -->|"Nada"| S["Estable"]
    Q -->|"El paso del tiempo"| N["Cambio abrupto"]
    Q -->|"El uso de cada acción"| D["Agotamiento"]
    S --> S1["F sigue siendo la mejor"]
    N --> N1["Tras 2.000 decisiones A sustituye a F"]
    D --> D1["Cada elección reduce el rendimiento futuro de ese brazo"]
```

En el cambio abrupto, todas las políticas se enfrentan al cambio en el mismo instante. Con agotamiento, cada política crea su propia trayectoria. Una acción todavía rentable para un agente puede estar casi agotada para otro.

## Qué incluye el MVP

| Componente | Dónde está | Qué hace |
|---|---|---|
| Decisión y aprendizaje | [engine.py](engine.py) · `Policy`, `step` | Selecciona una acción y registra su resultado. |
| Laboratorio | [engine.py](engine.py) · `Simulation` | Genera respuestas, mide decisiones y guarda el estado en JSON. |
| Experimento comparativo | [benchmark.py](benchmark.py) | Repite las nueve combinaciones con semillas emparejadas. |
| Evidencia | [results.csv](results.csv) | Conserva una fila por ejecución, 900 en total. |
| Pruebas | [test_engine.py](test_engine.py) | Comprueba aprendizaje, cambios, agotamiento, reproducibilidad y reinicio. |

El motor funciona sin red, credenciales ni modelos externos. El presupuesto se expresa en número de decisiones. Esta versión aprende a elegir entre acciones ya definidas. La generación de acciones, la interpretación de documentos y el razonamiento simbólico quedan fuera de su alcance.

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

### El mismo bucle en tres dominios

| Objetivo | Acciones disponibles | Cuándo devolver 1 |
|---|---|---|
| Encontrar pruebas que detecten fallos | Ejecutar una de varias familias de tests | Aparece un fallo reproducible que aún no estaba registrado. |
| Resolver tareas dentro de un plazo | Elegir entre varios algoritmos | La respuesta pasa la validación y llega a tiempo. |
| Descubrir estudios de running | Buscar por términos, referencias o citas | Aparece un estudio nuevo que cumple los criterios de inclusión. |

Estos son diseños posibles. Cada integración debe implementar la acción, verificar el resultado y conservar el historial que necesite para identificar duplicados.

**Antes de conectar un dominio**, decide qué recursos puede gastar cada intento. Si una búsqueda revisa 100 documentos y otra solo 5, premiar cualquier hallazgo puede favorecer a la más cara. Para comparar rendimiento por documento, iguala el presupuesto por intento o cambia la métrica.

El contrato actual encaja cuando las acciones son fijas y el resultado se conoce antes de la siguiente decisión. Si la mejor opción depende del tipo de tarea, conviene evaluar una política contextual. Si el resultado llega días después, habrá que vincular cada recompensa con la decisión pendiente.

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

**4.500.000 decisiones** · 3 entornos × 3 políticas × 100 semillas × 5.000 pasos.

Porcentaje medio de decisiones que produjeron un éxito. Cada bloque representa aproximadamente cinco puntos porcentuales.

```text
                       0%                  100%
Estable      Random    ██████████░░░░░░░░░░  49,2 %
             UCB1      █████████████████░░░  86,8 %
             Thompson  ██████████████████░░  89,6 %

Cambio       Random    █████████░░░░░░░░░░░  44,7 %
             UCB1      ██████████████████░░  89,9 %
             Thompson  ████████████████░░░░  82,1 %

Agotamiento  Random    ██████░░░░░░░░░░░░░░  30,4 %
             UCB1      ██████░░░░░░░░░░░░░░  31,9 %
             Thompson  ██████░░░░░░░░░░░░░░  31,5 %
```

- **Estable.** Thompson obtiene 4.480 éxitos de media. Elegir siempre F desde el principio daría 4.500 en expectativa.
- **Cambio.** Thompson acaba eligiendo el nuevo óptimo en el 100 % de las últimas 500 decisiones, pero UCB1 acumula 389 éxitos más de media porque se adapta antes.
- **Agotamiento.** La ventaja de UCB1 sobre Random se reduce a 1,46 puntos porcentuales. Es el escenario donde más interesa probar políticas que tengan en cuenta el desgaste de cada acción.

### Tabla completa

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

## Cómo ampliar el motor

| Si quieres cambiar… | Punto de extensión | Comprobación mínima |
|---|---|---|
| La tarea | Implementa `execute(i)` y pásala a `step`. | Comprueba que cada índice mantiene su significado y devuelve 0 o 1. |
| La estrategia | Amplía `POLICIES` y `Policy.select`. | Compara con Random usando las mismas semillas y presupuesto. |
| El entorno | Amplía `SCENARIOS` y `Simulation.execute`. | Prueba el instante de cambio y la continuidad tras guardar y cargar. |

Para una nueva política con memoria adicional, incluye ese estado en `save` y `load`. Si cambias el número de semillas, recalcula el valor crítico de Student en [benchmark.py](benchmark.py), fijado en 1,984 para 100 ejecuciones.

## Git

main conserva la base inicial. La primera entrega está en version/0.1.0. Crea cada rama version/X.Y.Z desde la última versión validada. Ejecuta las pruebas y actualiza resultados y documentación antes de cerrar cada versión.
