# Agente neurosimbólico para investigar el rendimiento en running

**v0.5.0** · Python 3.10+ · Biblioteca estándar · Ejecución local

El objetivo del proyecto es construir un **agente autónomo que busque artículos científicos sobre rendimiento en running, contraste sus resultados y decida qué investigar después**. Su motor de exploración es genérico y se puede reutilizar en otros dominios cambiando las acciones disponibles y los criterios de éxito.

**Estado de la v0.5.0.** El motor aprende en siete entornos simulados. [Knowledge Discovery](#knowledge-discovery) añade un corpus sintético, memoria de evidencias y reglas de novedad y contradicción. La integración con artículos reales y la extracción neuronal siguen pendientes.

## Del problema científico al motor genérico

Imagina que queremos saber si el entrenamiento de fuerza mejora la economía de carrera en corredores de fondo. Con un presupuesto de 100 consultas, ¿cuántas dedicaríamos a buscar por palabras clave, seguir referencias o localizar estudios con resultados contrarios?

| Componente | Función en el agente | Estado |
|---|---|---|
| Motor genérico | Aprende qué acción elegir a partir de los éxitos observados. | Implementado y evaluado en simulación |
| Búsqueda científica | Ejecuta consultas y descarta artículos duplicados. | Simulado por identificador |
| Lectura neuronal | Extrae población, intervención, resultados y fragmentos que los respaldan. | Pendiente |
| Razonamiento simbólico | Aplica reglas para determinar qué estudios son comparables y qué conclusiones admite su diseño. | Solo reglas sobre etiquetas sintéticas |

Una consulta podría contar como éxito si descubre un estudio nuevo, pertinente y verificable, tanto si apoya la hipótesis como si la contradice. El motor solo necesita recibir esa señal para actualizar su siguiente decisión.

## Knowledge Discovery

**¿Conviene seguir consultando una fuente muy precisa cuando empieza a devolver los mismos estudios?** En este entorno cada decisión recupera un registro. El valor de ese resultado depende de lo que ya se ha descubierto en cualquiera de las seis fuentes.

```mermaid
flowchart TD
    A["Política"] --> B["Elegir una fuente"]
    B --> C{"¿Documento nuevo, relevante y de calidad ≥ 0,5?"}
    C -->|No| D["Recompensa 0"]
    C -->|Sí| E["Guardar el ID como evidencia"]
    E --> F{"¿Es nueva la combinación de hipótesis, concepto y postura?"}
    F -->|No| D
    F -->|Sí| G["Recompensa 1"]
    G --> A
    D --> A
```

Por ejemplo, dos artículos que apoyan la misma afirmación aportan dos referencias y un punto. Un tercer artículo con la postura contraria añade otro punto y completa un par de evidencias opuestas. El agente no decide cuál es correcta.

### Corpus y fuentes

Cada semilla genera 10.000 registros de índice con 8.000 documentos únicos y 2.000 copias. De los únicos, 1.200 son relevantes y 120 de esos 1.200 tienen postura contraria. La calidad es un valor uniforme sintético. Hay 20 temas, 200 conceptos y 50 hipótesis. Cada documento contiene una sola afirmación. Los 100 corpus ofrecen en promedio 392,44 afirmaciones distintas que pasan los filtros.

Cada fuente selecciona con reemplazo un registro de su subconjunto especializado con la probabilidad indicada. En el resto de consultas muestrea el índice completo. Los nombres representan perfiles de recuperación simulados. No se procesan textos, autores, fechas ni redes de citas reales.

| Fuente | Subconjunto | Probabilidad |
|---|---|---:|
| keywords | Índice completo | 0 % de especialización |
| semantic | Relevantes | 55 % |
| citations | Relevantes con calidad ≥ 0,8 | 85 % |
| authors | Relevantes de las primeras 15 hipótesis | 75 % |
| recent | Relevantes de la segunda mitad del índice de documentos únicos barajado | 40 % |
| counter | Relevantes con postura contraria | 65 % |

### Ejecutar y reanudar

```python
from discovery import KnowledgeDiscovery

sim = KnowledgeDiscovery("meta", seed=42)
sim.run(500)
sim.save("discovery.local.json")
sim = KnowledgeDiscovery.load("discovery.local.json")
sim.run(4500)
print(sim.metrics())
print(next(iter(sim.evidence.items())))  # Afirmación e identificadores de respaldo
```

Ejecuta `python3 benchmark_discovery.py` para regenerar [discovery.csv](discovery.csv). El entorno reutiliza `Policy` y `step` de [engine.py](engine.py). [discovery.py](discovery.py) mantiene la memoria y las fuentes. El benchmark usa cuatro procesos y las mismas semillas 0–99 para las ocho políticas. Se emparejan corpus y secuencia aleatoria por fuente. Las políticas solo reciben la recompensa binaria. Los cuatro presupuestos son cortes de las mismas 800 trayectorias, con 4 millones de consultas en total.

### Afirmaciones nuevas por presupuesto

Medias y márgenes de los intervalos aproximados del 95 % sobre 100 semillas. Cada afirmación cuenta una vez aunque aparezca en varios documentos.

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 34.96 ± 0.81 | 134.27 ± 1.57 | 208.10 ± 1.79 | 347.92 ± 2.20 |
| ucb1 | 49.09 ± 0.84 | 166.41 ± 1.48 | 229.71 ± 1.82 | 345.03 ± 2.32 |
| thompson | 59.88 ± 0.91 | 172.93 ± 1.53 | 220.64 ± 1.85 | 328.65 ± 2.67 |
| discounted_ucb | 47.56 ± 0.77 | 158.83 ± 1.72 | 224.24 ± 1.85 | 348.70 ± 2.25 |
| discounted_thompson | 58.89 ± 0.88 | 171.35 ± 1.52 | 229.57 ± 1.81 | 351.03 ± 2.30 |
| sw_ucb | 49.09 ± 0.84 | 166.41 ± 1.48 | 227.24 ± 1.85 | 348.85 ± 2.25 |
| rotting_swa | 35.45 ± 0.76 | 134.54 ± 1.51 | 226.10 ± 1.78 | 351.87 ± 2.72 |
| meta | 56.39 ± 1.01 | 169.91 ± 1.59 | 227.26 ± 1.78 | 349.15 ± 2.44 |

**El presupuesto cambia la elección.** A 100 consultas Thompson obtiene 24,92 afirmaciones más que Random. A 5.000 dedica el 55,2 % de sus consultas a citas y termina con 328,65 afirmaciones, frente a las 347,92 de Random. SWA alcanza la mayor media final, pero su diferencia emparejada frente a Thompson con descuento es de 0,84 ± 1,51. Ese intervalo incluye cero. A 1.000, la ventaja de UCB1 sobre Thompson con descuento también es incierta (0,14 ± 0,58). Estas comparaciones son descriptivas y no están ajustadas por selección múltiple.

### Cobertura y redundancia a 5.000 consultas

| Política | Docs. únicos | Aceptados | Conceptos | Afirmaciones contrarias | Pares opuestos | Consultas repetidas |
|---|---:|---:|---:|---:|---:|---:|
| random | 2606.75 | 489.62 | 181.54 | 57.62 | 33.34 | 2393.25 |
| ucb1 | 2307.45 | 483.32 | 181.05 | 57.37 | 32.90 | 2692.55 |
| thompson | 1836.53 | 448.27 | 177.71 | 56.49 | 30.77 | 3163.47 |
| discounted_ucb | 2545.66 | 490.75 | 181.68 | 57.57 | 33.48 | 2454.34 |
| discounted_thompson | 2487.55 | 495.81 | 182.15 | 57.50 | 33.53 | 2512.45 |
| sw_ucb | 2528.81 | 491.35 | 181.68 | 57.56 | 33.49 | 2471.19 |
| rotting_swa | 2847.57 | 499.11 | 182.47 | 56.66 | 33.10 | 2152.43 |
| meta | 2358.16 | 491.88 | 181.98 | 57.29 | 33.27 | 2641.84 |

Los ocho métodos cubrieron las 50 hipótesis y los 20 temas al final. Las consultas repetidas incluyen tanto copias del índice como nuevas visitas al mismo documento. La recompensa favorece la novedad, sin bonificar la corroboración independiente. Contar posturas opuestas sobre etiquetas predefinidas no demuestra que el motor sepa resolver contradicciones científicas.

## Cómo se prueba el motor en simulación

Tienes 5.000 oportunidades para elegir entre seis acciones. Cada vez que eliges una, descubres si ha funcionado. Las otras cinco quedan sin observar. **¿Cuándo conviene repetir la mejor opción conocida y cuándo merece la pena probar otra?**

Este proyecto permite experimentar con esa decisión, conocida como el problema del *multi-armed bandit*. Cada acción es un **brazo**. La **política** decide qué brazo probar. El **entorno** devuelve un éxito (1) o un fracaso (0).

[Ver cómo aprende](#una-ejecución-paso-a-paso) · [Ejecutar el motor](#uso) · [Comparar resultados](#resultados-de-referencia) · [Adaptar a otro dominio](#integrar-otro-dominio) · [Historial de versiones](#historial-de-versiones)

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

### Ocho formas de elegir

| Política | Cómo decide | Qué permite comprobar |
|---|---|---|
| Random | Sortea una acción con igual probabilidad en cada paso. | Cuánto ganaríamos sin aprovechar la experiencia. |
| UCB1 | Suma a la tasa de éxito una bonificación que crece cuando una acción queda poco explorada. | Si merece la pena volver a probar opciones poco observadas. |
| Thompson Sampling | Sortea una tasa de éxito plausible por acción según su historial y elige la mayor. | Si la incertidumbre disponible basta para guiar la exploración. |
| Discounted UCB | Reduce el peso de todos los intentos y éxitos anteriores en cada paso. | Cómo afecta el olvido a la exploración de UCB. |
| Discounted Thompson | Aplica el mismo descuento a éxitos y fracasos antes de sumar la observación. | Si puede abandonar una preferencia obsoleta. |
| Sliding Window UCB | Calcula UCB con las últimas 500 decisiones globales. | Qué ocurre al descartar completamente el pasado lejano. |
| Rotting SWA | Compara los últimos 100 resultados de cada brazo. | Si la utilidad cae con el uso de cada acción. |
| Meta-Bandit | Elige un experto con Thompson con descuento y vigila las caídas de recompensa. | Cuánto cuesta aprender qué estrategia usar. |

### Cómo decide el Meta-Bandit

```mermaid
flowchart TD
    M["Selector Thompson con descuento"] -->|"Elige un experto"| E["UCB1 · Thompson · Thompson con descuento · SWA"]
    E --> A["Ejecutar una acción"]
    A --> R["Recompensa observada 0 o 1"]
    R -->|"Crédito solo al elegido"| M
    R -->|"Actualizar el brazo ejecutado"| E
    R --> D["Comparar dos bloques de 50"]
    D -->|"Caída pronunciada"| X["Reiniciar aprendizaje y conservar totales"]
```

El selector trata a los cuatro expertos como brazos. Solo el elegido propone una acción. Todos actualizan sus estimaciones de esa acción con la misma observación. El coste en decisiones es idéntico al de una política individual, aunque hay más trabajo de CPU. El selector desconoce el escenario, la duración y las probabilidades ocultas. En el entorno contextual cada categoría mantiene su propio selector.

Desde la observación 100, cada 10 pasos se compara la tasa de éxito de las 50 observaciones anteriores con la de las 50 más recientes. Con p igual a la media de las 100, se reinicia si la caída supera tanto 0,25 como 3√(2p(1−p)/50). Este umbral heurístico usa tendencia y variabilidad. Puede dispararse por azar o por el desgaste que causa el propio agente. Conserva el presupuesto consumido, los generadores y los totales históricos. El detector vuelve a reunir 100 datos tras cada reinicio.

```python
from engine import EXPERTS, Simulation

sim = Simulation("non_stationary", "meta", seed=42)
sim.run(5000)
print(sum(sim.policy.wins), dict(zip(EXPERTS, sim.policy.selector.n)))
print(sim.policy.resets)
```

El descuento es 0,995 por paso, con una vida media de unas 138 decisiones. UCB usa los recuentos efectivos para el total y para cada brazo. Un brazo sin datos tiene prioridad. Thompson mantiene el prior Beta(1,1).

La variante de [Sliding-Window Average para rotting bandits](https://proceedings.neurips.cc/paper_files/paper/2017/file/97d98119037c5b8a9663cb21fb8ebf47-Paper.pdf) empieza con 100 rondas de los seis brazos. Después elige la mayor media reciente por brazo y resuelve empates por índice. La ventana es fija. Si un brazo deja de usarse, su estimación queda congelada. Ninguna política recibe las tasas de desgaste. Los parámetros se fijaron antes del ensayo y se mantuvieron en los seis entornos.

### Seis formas de cambiar el entorno

```mermaid
flowchart TD
    Q{"¿Qué cambia la probabilidad de éxito?"}
    Q -->|"Nada"| S["Estable"]
    Q -->|"El paso del tiempo"| N["Cambio abrupto"]
    Q -->|"El uso de cada acción"| D["Agotamiento"]
    Q -->|"Descanso"| R["Recuperación tras el uso"]
    Q -->|"Uso y cambio externo"| M["Dinámica mixta"]
    Q -->|"Categoría observada"| C["Contextual"]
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
| Experimento comparativo | [benchmark.py](benchmark.py) | Repite las 48 combinaciones con semillas emparejadas. |
| Evidencia | [results.csv](results.csv) | Conserva una fila por ejecución, 4.800 en total. |
| Pruebas | [test_engine.py](test_engine.py) | Comprueba aprendizaje, cambios, agotamiento, reproducibilidad y reinicio. |

El motor funciona sin red, credenciales ni modelos externos. El presupuesto se expresa en número de decisiones. Esta versión aprende a elegir entre acciones ya definidas. La generación de acciones y la interpretación de texto científico quedan fuera de su alcance.

## Uso

Para el entorno documental ejecuta `python3 benchmark_discovery.py`. Los comandos siguientes ejecutan las pruebas y el benchmark clásico por separado.

Python 3.10 o posterior, solo biblioteca estándar. Ejecución de referencia con Python 3.15.3. Desde la raíz del repositorio:

```sh
python3 -m unittest -v
python3 benchmark.py
```

El segundo comando utiliza cuatro procesos, sustituye [results.csv](results.csv) y [budgets.csv](budgets.csv) y muestra medias e intervalos del 95 % para recompensa, regret, porcentaje óptimo global y final, seguidos del número de adaptaciones y su demora media. Un guion indica ausencia de observaciones. El tiempo de adaptación solo aplica al cambio abrupto.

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

Usa archivos propios y la misma versión de Python. El guardado JSON incluye contadores, historial reciente, probabilidades y generadores aleatorios. Es específico del simulador. La prueba de reinicio compara el estado final completo en las 48 combinaciones.

## Diseño experimental

Se ejecutan 100 semillas (0–99) por combinación, 5.000 decisiones por semilla. Cada brazo tiene un flujo aleatorio propio compartido por semilla entre políticas. La selección usa otro generador. En escenarios dinámicos las probabilidades pueden diferir según la trayectoria. Cada ejecución comienza sin aprendizaje previo.

- **Random** elige uniformemente.
- **UCB1** prueba cada brazo una vez y maximiza media + √(2 ln(t)/n), con t decisiones previas y n usos del brazo.
- **Thompson** extrae una muestra Beta(1 + éxitos, 1 + fracasos) por brazo y elige la mayor.

Las probabilidades iniciales de A a F son (0.10, 0.25, 0.40, 0.55, 0.75, 0.90).

- **stationary** mantiene esas probabilidades.
- **non_stationary** cambia a (0.95, 0.60, 0.40, 0.30, 0.20, 0.05) tras 2.000 decisiones.
- **depletion** usa pᵢ(n) = pᵢ(0) exp(−λᵢ n) tras n usos de ese brazo. Las tasas elegidas para el ensayo son (0.0001, 0.0002, 0.0004, 0.0008, 0.0015, 0.003).
- **replenishment** desgasta el brazo elegido multiplicando su probabilidad actual por exp(−λᵢ). Cada brazo inactivo recupera el 0,2 % de la distancia a su probabilidad inicial por paso. Una pausa de 347 pasos recupera aproximadamente la mitad de la pérdida.
- **mixed_dynamics** mantiene la fórmula de agotamiento. Desde la decisión 2.001 sustituye la base inicial por la de `non_stationary` y conserva el número de usos y la tasa de desgaste de cada brazo.
- **contextual** sortea una categoría uniforme antes de cada decisión. Las ocho estrategias usan una instancia independiente por categoría. Sus ventanas y descuentos avanzan solo cuando se observa esa categoría. La semilla fija la misma secuencia para todas las estrategias. La política recibe la categoría mediante la selección de instancia y desconoce las probabilidades.

| Categoría | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 10 % | 25 % | 40 % | 55 % | 75 % | **90 %** |
| 1 | 40 % | 55 % | 75 % | **90 %** | 10 % | 25 % |
| 2 | 75 % | **90 %** | 10 % | 25 % | 40 % | 55 % |

En este diseño, conociendo la categoría y la matriz se esperan 4.500 éxitos de 5.000. Sin observar la categoría, el mejor brazo fijo consigue en expectativa 2.833,33. Las categorías son independientes entre pasos. El motor no generaliza a categorías nuevas.

Para reproducir una ejecución, usa `Simulation("contextual", "thompson", seed=42)` y llama a `run(5000)`. Consulta `sim.policy.n` para los totales y `sim.contexts[c].n` para los intentos de cada categoría. El guardado incluye los historiales por categoría y el generador de contextos.

## Resultados de referencia

Los siguientes resultados corresponden a los seis entornos probabilísticos de v0.4.0. El séptimo entorno utiliza métricas documentales propias en [Knowledge Discovery](#knowledge-discovery).

**24.000.000 decisiones** · 6 entornos × 8 políticas × 100 semillas × 5.000 pasos.

### Comparación por presupuesto

Las 4.800 trayectorias se miden en cuatro puntos. Cada columna muestra éxitos acumulados medios. Los 19.200 registros de [budgets.csv](budgets.csv) comparten prefijos y no son ensayos independientes. El cambio externo llega después del paso 2.000. Por eso las tres primeras columnas coinciden entre estable y cambio abrupto, y entre agotamiento y dinámica mixta.

**Thompson gana en los seis entornos con 100 y 500 pasos.** A 1.000 gana Thompson con descuento en agotamiento, recuperación y dinámica mixta. A 5.000 el selector supera a la mejor alternativa en cambio abrupto. La tabla muestra Meta menos la mejor política individual elegida por media en cada entorno. Los márgenes son IC aproximados del 95 % sobre diferencias emparejadas por semilla. Son descriptivos, sin ajuste por selección del rival ni comparaciones múltiples.

| Entorno | Meta a 5.000 | Mejor individual | Diferencia ± margen |
|---|---:|---|---:|
| stationary | 4369.49 | thompson | -110.64 ± 2.47 |
| non_stationary | 4508.64 | ucb1 | 13.52 ± 4.27 |
| depletion | 1628.25 | rotting_swa | -35.42 ± 3.13 |
| replenishment | 2536.23 | ucb1 | -23.84 ± 2.72 |
| mixed_dynamics | 3245.02 | ucb1 | -22.37 ± 14.99 |
| contextual | 4333.48 | thompson | -109.89 ± 2.97 |

#### Qué expertos eligió el selector

Porcentaje de decisiones a 5.000 pasos y reinicios medios por ejecución. Los contadores se acumulan incluso cuando se reinicia el aprendizaje. En el escenario contextual se suman los tres selectores. La frecuencia de selección no mide cuánto habría ganado cada experto por separado.

| Entorno | UCB1 | Thompson | Thompson con descuento | SWA | Reinicios |
|---|---:|---:|---:|---:|---:|
| stationary | 3.2 % | 77.7 % | 18.1 % | 1.0 % | 0.05 |
| non_stationary | 1.8 % | 75.3 % | 22.0 % | 0.9 % | 1.03 |
| depletion | 17.2 % | 27.8 % | 33.4 % | 21.5 % | 0.83 |
| replenishment | 19.6 % | 44.9 % | 28.7 % | 6.8 % | 1.03 |
| mixed_dynamics | 22.1 % | 33.1 % | 26.8 % | 17.9 % | 0.79 |
| contextual | 2.5 % | 70.3 % | 26.0 % | 1.2 % | 0.07 |

#### stationary

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 49.28 | 246.79 | 491.18 | 2457.90 |
| ucb1 | 66.89 | 385.75 | 810.78 | 4342.39 |
| thompson | **80.11** | **434.68** | **882.85** | **4480.13** |
| discounted_ucb | 64.95 | 347.95 | 703.79 | 3560.07 |
| discounted_thompson | 79.76 | 424.24 | 856.95 | 4315.84 |
| sw_ucb | 66.89 | 385.75 | 771.09 | 3857.79 |
| rotting_swa | 48.76 | 245.66 | 654.13 | 4255.20 |
| meta | 75.95 | 423.30 | 860.97 | 4369.49 |

#### non_stationary

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 49.28 | 246.79 | 491.18 | 2235.38 |
| ucb1 | 66.89 | 385.75 | 810.78 | 4495.12 |
| thompson | **80.11** | **434.68** | **882.85** | 4106.29 |
| discounted_ucb | 64.95 | 347.95 | 703.79 | 3646.54 |
| discounted_thompson | 79.76 | 424.24 | 856.95 | 4452.87 |
| sw_ucb | 66.89 | 385.75 | 771.09 | 4011.73 |
| rotting_swa | 48.76 | 245.66 | 654.13 | 2841.09 |
| meta | 75.95 | 423.30 | 860.97 | **4508.64** |

#### depletion

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 48.66 | 232.11 | 437.06 | 1522.34 |
| ucb1 | 63.67 | 296.43 | 523.09 | 1595.30 |
| thompson | **72.63** | **305.67** | 521.67 | 1575.87 |
| discounted_ucb | 62.04 | 283.36 | 504.31 | 1587.93 |
| discounted_thompson | 72.16 | 304.60 | **528.02** | 1638.11 |
| sw_ucb | 63.67 | 296.43 | 517.01 | 1605.61 |
| rotting_swa | 48.15 | 231.50 | 491.42 | **1663.67** |
| meta | 69.39 | 298.70 | 520.40 | 1628.25 |

#### replenishment

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 48.69 | 235.04 | 456.55 | 2184.04 |
| ucb1 | 63.73 | 305.78 | 572.07 | **2560.07** |
| thompson | **72.71** | **313.78** | 571.10 | 2500.35 |
| discounted_ucb | 62.08 | 291.89 | 547.52 | 2497.99 |
| discounted_thompson | 72.23 | 312.66 | **573.52** | 2550.75 |
| sw_ucb | 63.73 | 305.78 | 564.08 | 2535.99 |
| rotting_swa | 48.18 | 234.47 | 522.25 | 2431.43 |
| meta | 69.47 | 306.87 | 566.05 | 2536.23 |

#### mixed_dynamics

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 48.66 | 232.11 | 437.06 | 1805.85 |
| ucb1 | 63.67 | 296.43 | 523.09 | **3267.39** |
| thompson | **72.63** | **305.67** | 521.67 | 3006.30 |
| discounted_ucb | 62.04 | 283.36 | 504.31 | 2823.85 |
| discounted_thompson | 72.16 | 304.60 | **528.02** | 3229.81 |
| sw_ucb | 63.67 | 296.43 | 517.01 | 3014.93 |
| rotting_swa | 48.15 | 231.50 | 491.42 | 2163.50 |
| meta | 69.39 | 298.70 | 520.40 | 3245.02 |

#### contextual

| Política | 100 | 500 | 1.000 | 5.000 |
|---|---:|---:|---:|---:|
| random | 49.42 | 246.84 | 491.34 | 2457.53 |
| ucb1 | 60.45 | 351.36 | 746.43 | 4165.17 |
| thompson | **70.29** | **413.80** | **856.08** | **4443.37** |
| discounted_ucb | 60.22 | 334.23 | 687.96 | 3539.06 |
| discounted_thompson | 69.80 | 407.46 | 838.52 | 4294.85 |
| sw_ucb | 60.45 | 351.36 | 746.43 | 3824.19 |
| rotting_swa | 49.33 | 246.40 | 491.93 | 3762.97 |
| meta | 64.84 | 398.33 | 832.92 | 4333.48 |

### Qué política obtuvo más éxitos en cada entorno

| Entorno | Mayor recompensa media | Éxitos de 5.000 |
|---|---|---:|
| Estable | Thompson | 4.480,13 |
| Cambio abrupto | Meta-Bandit | 4.508,64 |
| Agotamiento | Rotting SWA | 1.663,67 |
| Recuperación | UCB1 | 2.560,07 |
| Dinámica mixta | UCB1 | 3.267,39 |
| Contextual | Thompson por categoría | 4.443,37 |

Compara las políticas dentro de cada entorno. La dificultad y el rendimiento máximo cambian de una fila a otra. Con recuperación, UCB1 aventaja a Discounted Thompson en solo 9,32 éxitos de 5.000. En el entorno contextual, SWA termina con un 99,99 % de elecciones óptimas, pero dedica 600 decisiones por categoría a inicializar sus ventanas. Thompson acumula más éxitos durante el ensayo.

### Agotamiento · diferencia frente a UCB1

Cada fila compara los éxitos de dos políticas con la misma semilla. El margen corresponde al IC del 95 % de las 100 diferencias emparejadas, sin corrección por comparaciones múltiples. Las victorias cuentan diferencias estrictamente positivas.

| Política | Éxitos | Diferencia media ± margen | Victorias de 100 |
|---|---:|---:|---:|
| rotting_swa | 1663.67 | 68.37 ± 3.73 | 100 |
| discounted_thompson | 1638.11 | 42.81 ± 3.11 | 100 |
| meta | 1628.25 | 32.95 ± 3.74 | 99 |
| sw_ucb | 1605.61 | 10.31 ± 2.61 | 76 |
| discounted_ucb | 1587.93 | -7.37 ± 2.98 | 24 |
| thompson | 1575.87 | -19.43 ± 3.19 | 7 |
| random | 1522.34 | -72.96 ± 4.62 | 0 |

```text
Cambio en éxitos por 5.000 decisiones frente a UCB1
Random                 ███████████████│               −73,0
Thompson                          ████│               −19,4
Discounted UCB                       █│                −7,4
Sliding Window UCB                    │██             +10,3
Meta-Bandit                           │███████        +33,0
Discounted Thompson                   │█████████      +42,8
Rotting SWA                           │██████████████ +68,4
```

**SWA obtiene más éxitos acumulados con agotamiento**, aunque Discounted Thompson tiene menor pseudorregret. El mejor brazo disponible en cada instante depende de qué brazos ha consumido cada política. El pseudorregret compara trayectorias con referencias distintas.

En el entorno estable gana Thompson clásico. Con cambio abrupto gana el Meta-Bandit y SWA deja de explorar el brazo que pasa a ser óptimo. Discounted Thompson ofrece un compromiso cuando se desconoce el tipo de cambio.

### Tabla completa a 5.000 pasos

Medias de 100 ejecuciones. Los márgenes son intervalos de confianza aproximados del 95 % para la media, calculados con t de Student (99 grados de libertad). La recompensa cuenta éxitos. El pseudorregret suma la diferencia entre la mayor probabilidad disponible antes de cada acción y la elegida. Óptimo mide el porcentaje de decisiones que eligieron esa mayor probabilidad.

| Entorno | Política | Recompensa | Pseudorregret | Óptimo % | Últimas 500 % |
|---|---|---:|---:|---:|---:|
| stationary | random | 2457.90 ± 7.27 | 2041.71 ± 4.01 | 16.64 | 16.59 |
| stationary | ucb1 | 4342.39 ± 5.53 | 157.14 ± 3.22 | 88.51 | 95.52 |
| stationary | thompson | 4480.13 ± 5.01 | 21.58 ± 1.47 | 98.53 | 99.79 |
| stationary | discounted_ucb | 3560.07 ± 5.79 | 939.57 ± 3.59 | 47.22 | 46.99 |
| stationary | discounted_thompson | 4315.84 ± 6.01 | 184.61 ± 2.80 | 88.73 | 88.60 |
| stationary | sw_ucb | 3857.79 ± 5.68 | 642.43 ± 4.60 | 60.41 | 59.94 |
| stationary | rotting_swa | 4255.20 ± 4.87 | 245.72 ± 0.55 | 89.90 | 99.79 |
| stationary | meta | 4369.49 ± 6.20 | 130.90 ± 2.96 | 92.42 | 92.64 |
| non_stationary | random | 2235.38 ± 7.00 | 2416.22 ± 4.11 | 16.72 | 16.83 |
| non_stationary | ucb1 | 4495.12 ± 5.46 | 153.70 ± 4.69 | 90.95 | 99.62 |
| non_stationary | thompson | 4106.29 ± 30.89 | 543.13 ± 30.15 | 86.81 | 100.00 |
| non_stationary | discounted_ucb | 3646.54 ± 4.19 | 997.99 ± 4.08 | 56.96 | 63.39 |
| non_stationary | discounted_thompson | 4452.87 ± 4.76 | 196.18 ± 3.51 | 91.62 | 95.61 |
| non_stationary | sw_ucb | 4011.73 ± 4.62 | 633.34 ± 4.24 | 70.66 | 77.75 |
| non_stationary | rotting_swa | 2841.09 ± 41.59 | 1806.42 ± 41.86 | 29.97 | 0.00 |
| non_stationary | meta | 4508.64 ± 4.65 | 141.08 ± 2.84 | 94.12 | 97.18 |
| depletion | random | 1522.34 ± 5.93 | 764.76 ± 4.83 | 16.70 | 16.72 |
| depletion | ucb1 | 1595.30 ± 7.06 | 405.71 ± 6.06 | 29.71 | 31.50 |
| depletion | thompson | 1575.87 ± 7.82 | 500.04 ± 14.23 | 33.00 | 45.99 |
| depletion | discounted_ucb | 1587.93 ± 6.59 | 446.29 ± 3.18 | 24.24 | 22.56 |
| depletion | discounted_thompson | 1638.11 ± 6.48 | 281.21 ± 5.92 | 34.15 | 30.00 |
| depletion | meta | 1628.25 | 32.95 ± 3.74 | 99 |
| sw_ucb | 1605.61 ± 6.58 | 379.20 ± 3.90 | 27.00 | 24.45 |
| depletion | rotting_swa | 1663.67 ± 6.49 | 327.07 ± 5.94 | 29.54 | 20.57 |
| depletion | meta | 1628.25 ± 6.97 | 331.30 ± 7.87 | 33.16 | 29.66 |
| replenishment | random | 2184.04 ± 6.80 | 1376.76 ± 6.89 | 16.65 | 16.59 |
| replenishment | ucb1 | 2560.07 ± 8.05 | 271.67 ± 4.82 | 31.97 | 29.76 |
| replenishment | thompson | 2500.35 ± 12.40 | 262.07 ± 13.97 | 26.60 | 27.52 |
| replenishment | discounted_ucb | 2497.99 ± 6.33 | 597.33 ± 3.90 | 26.66 | 25.62 |
| replenishment | discounted_thompson | 2550.75 ± 7.51 | 368.34 ± 6.51 | 30.82 | 28.89 |
| replenishment | sw_ucb | 2535.99 ± 7.04 | 500.76 ± 4.80 | 28.13 | 26.48 |
| replenishment | rotting_swa | 2431.43 ± 10.04 | 777.86 ± 19.12 | 20.02 | 11.87 |
| replenishment | meta | 2536.23 ± 8.04 | 353.41 ± 8.66 | 30.48 | 28.55 |
| mixed_dynamics | random | 1805.85 ± 6.52 | 2119.32 ± 4.74 | 16.69 | 16.83 |
| mixed_dynamics | ucb1 | 3267.39 ± 17.01 | 287.85 ± 30.73 | 67.22 | 100.00 |
| mixed_dynamics | thompson | 3006.30 ± 64.20 | 665.37 ± 88.67 | 56.65 | 93.46 |
| mixed_dynamics | discounted_ucb | 2823.85 ± 6.29 | 799.71 ± 3.90 | 47.97 | 56.52 |
| mixed_dynamics | discounted_thompson | 3229.81 ± 6.21 | 271.48 ± 5.82 | 68.60 | 85.07 |
| mixed_dynamics | sw_ucb | 3014.93 ± 6.50 | 549.85 ± 4.55 | 56.16 | 67.96 |
| mixed_dynamics | rotting_swa | 2163.50 ± 10.45 | 1776.23 ± 9.36 | 11.74 | 0.00 |
| mixed_dynamics | meta | 3245.02 ± 9.14 | 273.15 ± 11.52 | 69.45 | 94.82 |
| contextual | random | 2457.53 ± 7.72 | 2043.49 ± 3.96 | 16.60 | 16.70 |
| contextual | ucb1 | 4165.17 ± 5.84 | 333.88 ± 4.27 | 77.00 | 89.14 |
| contextual | thompson | 4443.37 ± 5.48 | 56.46 ± 2.22 | 96.08 | 99.30 |
| contextual | discounted_ucb | 3539.06 ± 5.73 | 958.87 ± 3.67 | 46.50 | 47.06 |
| contextual | discounted_thompson | 4294.85 ± 6.34 | 203.82 ± 3.15 | 87.48 | 89.01 |
| contextual | sw_ucb | 3824.19 ± 6.03 | 674.12 ± 4.19 | 59.08 | 48.61 |
| contextual | rotting_swa | 3762.97 ± 4.59 | 735.26 ± 0.18 | 69.97 | 99.99 |
| contextual | meta | 4333.48 ± 6.51 | 165.74 ± 3.63 | 90.89 | 93.76 |

En el cambio, la demora se mide al cierre del primer bloque no solapado de 100 decisiones posteriores al cambio con al menos 80 elecciones del nuevo óptimo. Sliding Window UCB tardó 170 decisiones de media, UCB1 178, Discounted Thompson 203 y Thompson 733. Los cuatro llegaron en 100/100 ensayos. Discounted UCB llegó en solo 16/100, con 100 pasos de media entre esos 16. Random y SWA no llegaron en ningún ensayo. El Meta-Bandit alcanzó el umbral en 100/100, con una demora media de 200.0 pasos entre esas ejecuciones. El CSV deja delay vacío cuando no se alcanza el umbral o no aplica.

Con agotamiento, cada política modifica sus futuras oportunidades. El pseudorregret usa el mejor brazo inmediato de su propia trayectoria. Para comparar políticas en ese entorno prioriza la recompensa acumulada. Estos resultados no demuestran transferencia a documentos reales.

## Cómo ampliar el motor

| Si quieres cambiar… | Punto de extensión | Comprobación mínima |
|---|---|---|
| La tarea | Implementa `execute(i)` y pásala a `step`. | Comprueba que cada índice mantiene su significado y devuelve 0 o 1. |
| La estrategia | Amplía `POLICIES` y `Policy.select`. | Compara con Random usando las mismas semillas y presupuesto. |
| El entorno | Amplía `SCENARIOS` y `Simulation.execute`. | Prueba el instante de cambio y la continuidad tras guardar y cargar. |

Para una nueva política con memoria adicional, incluye ese estado en `save` y `load`. Si cambias el número de semillas, recalcula el valor crítico de Student en [benchmark.py](benchmark.py), fijado en 1,984 para 100 ejecuciones.

## Historial de versiones

### v0.5.0 · Knowledge Discovery

Rama `version/0.5.0` · [Resultados documentales](discovery.csv) · [Diseño y comparación](#knowledge-discovery)

**¿Qué estrategias descubren más afirmaciones nuevas?** Incorporamos un corpus sintético compartido, seis perfiles de búsqueda, deduplicación, trazabilidad por documento y detección de posturas opuestas. El nuevo benchmark registra la cobertura y las consultas por fuente sin modificar las series históricas.

- **Validación.** 19 pruebas del proyecto, 800 trayectorias documentales y 3.200 mediciones. La reanudación conserva evidencias y decisiones en las ocho políticas.
- **Hallazgo.** Thompson lidera con 100 y 500 consultas. A 5.000, SWA y Thompson con descuento quedan muy próximos. La distribución de fuentes es sintética y condiciona el resultado.

### v0.4.0 · Selección de expertos y presupuestos

Rama `version/0.4.0` · [Resultados finales](results.csv) · [Trayectorias por presupuesto](budgets.csv)

**¿Compensa aprender qué estrategia usar?** Añadimos un selector con cuatro expertos, detección de caídas de recompensa y persistencia de los estados internos. El benchmark registra las decisiones de cada experto, los reinicios y cuatro presupuestos por semilla.

- **Validación.** 15 pruebas, 48 combinaciones y 4.800 trayectorias. Se reprodujeron las 4.200 filas de v0.3.0.
- **Hallazgo.** El Meta-Bandit supera a UCB1 en 13,52 éxitos de media bajo cambio abrupto a 5.000 pasos. Thompson sigue siendo preferible en los presupuestos cortos de este ensayo. El diseño no aísla el efecto del detector frente al de combinar expertos.

### v0.3.0 · Recuperación, dinámica mixta y contexto

Rama `version/0.3.0` · [Resultados de v0.3.0](https://github.com/jorbelca/agente_neurosimbolico/blob/version/0.3.0/results.csv)

**¿Qué ocurre si una acción vuelve a ser útil, cambia el entorno mientras se desgasta o conocemos el tipo de tarea?** Añadimos tres simulaciones y guardamos el aprendizaje y los generadores aleatorios de cada categoría para reanudar las ejecuciones.

- **Validación.** 12 pruebas, 42 combinaciones y 4.200 ejecuciones. Las 2.100 filas de v0.2.0 se reprodujeron exactamente.
- **Hallazgo.** UCB1 obtuvo la mayor recompensa media con recuperación y dinámica mixta. Thompson eligió el brazo óptimo en el 96,08 % de los pasos con contexto observable. Los resultados dependen de la recuperación elegida y de que las categorías se conozcan antes de decidir.

### v0.2.0 · Políticas adaptativas

[Rama version/0.2.0](https://github.com/jorbelca/agente_neurosimbolico/tree/version/0.2.0) · [Resultados de v0.2.0](https://github.com/jorbelca/agente_neurosimbolico/blob/version/0.2.0/results.csv)

**¿Cuándo conviene olvidar experiencias antiguas?** Incorporamos Discounted UCB, Discounted Thompson, Sliding Window UCB y Rotting SWA. El motor guarda y recupera los recuentos ponderados y las ventanas de cada política. El benchmark compara cada estrategia con UCB1 usando las mismas semillas en el entorno de agotamiento.

- **Validación.** 9 pruebas, 7 políticas y 2.100 ejecuciones. Las 900 ejecuciones originales reprodujeron los resultados de v0.1.0.
- **Hallazgo.** Con agotamiento, SWA logró 68,37 éxitos más que UCB1 por cada 5.000 decisiones y lo superó en las 100 semillas. Con cambio abrupto, SWA no alcanzó el umbral de adaptación en ninguna de ellas.

### v0.1.0 · Motor y simulador iniciales

[Rama version/0.1.0](https://github.com/jorbelca/agente_neurosimbolico/tree/version/0.1.0) · [Resultados de v0.1.0](https://github.com/jorbelca/agente_neurosimbolico/blob/version/0.1.0/results.csv)

**¿Aprende el motor a elegir mejor que al azar?** Implementamos el ciclo de decisión con recompensa binaria, las políticas Random, UCB1 y Thompson Sampling, y tres entornos simulados. Añadimos guardado y reanudación en JSON y exportación de resultados por semilla en CSV.

- **Validación.** 6 pruebas, 3 políticas y 900 ejecuciones. Verificamos que una pausa y reanudación conserva el estado exacto de la simulación.
- **Hallazgo.** Thompson eligió el brazo óptimo en el 99,79 % de las últimas 500 decisiones en el entorno estable. Con agotamiento, UCB1 superó a Random en un 4,79 % de recompensa, lo que motivó el estudio de políticas adaptativas.

### Cómo documentar cada entrega

Crea la rama `version/X.Y.Z` desde `main` actualizado. Antes de fusionarla, añade una entrada al principio de este historial con el enlace a la rama, el objetivo, los cambios y las pruebas realizadas. Si cambia el experimento, enlaza sus resultados y resume el hallazgo principal y sus límites. Conserva las entradas anteriores.
