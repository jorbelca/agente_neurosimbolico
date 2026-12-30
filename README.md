# Motor de exploración autónoma

**v0.3.0** · Python 3.10+ · Biblioteca estándar · Ejecución local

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

### Siete formas de elegir

| Política | Cómo decide | Qué permite comprobar |
|---|---|---|
| Random | Sortea una acción con igual probabilidad en cada paso. | Cuánto ganaríamos sin aprovechar la experiencia. |
| UCB1 | Suma a la tasa de éxito una bonificación que crece cuando una acción queda poco explorada. | Si merece la pena volver a probar opciones poco observadas. |
| Thompson Sampling | Sortea una tasa de éxito plausible por acción según su historial y elige la mayor. | Si la incertidumbre disponible basta para guiar la exploración. |
| Discounted UCB | Reduce el peso de todos los intentos y éxitos anteriores en cada paso. | Cómo afecta el olvido a la exploración de UCB. |
| Discounted Thompson | Aplica el mismo descuento a éxitos y fracasos antes de sumar la observación. | Si puede abandonar una preferencia obsoleta. |
| Sliding Window UCB | Calcula UCB con las últimas 500 decisiones globales. | Qué ocurre al descartar completamente el pasado lejano. |
| Rotting SWA | Compara los últimos 100 resultados de cada brazo. | Si la utilidad cae con el uso de cada acción. |

El descuento es 0,995 por paso, con una vida media de unas 138 decisiones. UCB usa los recuentos efectivos para el total y para cada brazo. Un brazo sin datos tiene prioridad. Thompson mantiene el prior Beta(1,1).

La variante de [Sliding-Window Average para rotting bandits](https://proceedings.neurips.cc/paper_files/paper/2017/file/97d98119037c5b8a9663cb21fb8ebf47-Paper.pdf) empieza con 100 rondas de los seis brazos. Después elige la mayor media reciente por brazo y resuelve empates por índice. La ventana es fija. Si un brazo deja de usarse, su estimación queda congelada. Ninguna política recibe las tasas de desgaste. Los parámetros se fijaron antes del ensayo y se mantuvieron en los tres entornos.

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
| Experimento comparativo | [benchmark.py](benchmark.py) | Repite las 42 combinaciones con semillas emparejadas. |
| Evidencia | [results.csv](results.csv) | Conserva una fila por ejecución, 4.200 en total. |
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

Usa archivos propios y la misma versión de Python. El guardado JSON incluye contadores, historial reciente, probabilidades y generadores aleatorios. Es específico del simulador. La prueba de reinicio compara el estado final completo en las 42 combinaciones.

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
- **contextual** sortea una categoría uniforme antes de cada decisión. Las siete estrategias usan una instancia independiente por categoría. Sus ventanas y descuentos avanzan solo cuando se observa esa categoría. La semilla fija la misma secuencia para todas las estrategias. La política recibe la categoría mediante la selección de instancia y desconoce las probabilidades.

| Categoría | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 10 % | 25 % | 40 % | 55 % | 75 % | **90 %** |
| 1 | 40 % | 55 % | 75 % | **90 %** | 10 % | 25 % |
| 2 | 75 % | **90 %** | 10 % | 25 % | 40 % | 55 % |

En este diseño, conociendo la categoría y la matriz se esperan 4.500 éxitos de 5.000. Sin observar la categoría, el mejor brazo fijo consigue en expectativa 2.833,33. Las categorías son independientes entre pasos. El motor no generaliza a categorías nuevas.

Para reproducir una ejecución, usa `Simulation("contextual", "thompson", seed=42)` y llama a `run(5000)`. Consulta `sim.policy.n` para los totales y `sim.contexts[c].n` para los intentos de cada categoría. El guardado incluye los historiales por categoría y el generador de contextos.

## Resultados de referencia

**21.000.000 decisiones** · 6 entornos × 7 políticas × 100 semillas × 5.000 pasos.

### Qué política obtuvo más éxitos en cada entorno

| Entorno | Mayor recompensa media | Éxitos de 5.000 |
|---|---|---:|
| Estable | Thompson | 4.480,13 |
| Cambio abrupto | UCB1 | 4.495,12 |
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
Discounted Thompson                   │█████████      +42,8
Rotting SWA                           │██████████████ +68,4
```

**SWA obtiene más éxitos acumulados con agotamiento**, aunque Discounted Thompson tiene menor pseudorregret. El mejor brazo disponible en cada instante depende de qué brazos ha consumido cada política. El pseudorregret compara trayectorias con referencias distintas.

En el entorno estable gana Thompson clásico. Con cambio abrupto gana UCB1 y SWA deja de explorar el brazo que pasa a ser óptimo. Discounted Thompson ofrece un compromiso cuando se desconoce el tipo de cambio.

### Tabla completa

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
| non_stationary | random | 2235.38 ± 7.00 | 2416.22 ± 4.11 | 16.72 | 16.83 |
| non_stationary | ucb1 | 4495.12 ± 5.46 | 153.70 ± 4.69 | 90.95 | 99.62 |
| non_stationary | thompson | 4106.29 ± 30.89 | 543.13 ± 30.15 | 86.81 | 100.00 |
| non_stationary | discounted_ucb | 3646.54 ± 4.19 | 997.99 ± 4.08 | 56.96 | 63.39 |
| non_stationary | discounted_thompson | 4452.87 ± 4.76 | 196.18 ± 3.51 | 91.62 | 95.61 |
| non_stationary | sw_ucb | 4011.73 ± 4.62 | 633.34 ± 4.24 | 70.66 | 77.75 |
| non_stationary | rotting_swa | 2841.09 ± 41.59 | 1806.42 ± 41.86 | 29.97 | 0.00 |
| depletion | random | 1522.34 ± 5.93 | 764.76 ± 4.83 | 16.70 | 16.72 |
| depletion | ucb1 | 1595.30 ± 7.06 | 405.71 ± 6.06 | 29.71 | 31.50 |
| depletion | thompson | 1575.87 ± 7.82 | 500.04 ± 14.23 | 33.00 | 45.99 |
| depletion | discounted_ucb | 1587.93 ± 6.59 | 446.29 ± 3.18 | 24.24 | 22.56 |
| depletion | discounted_thompson | 1638.11 ± 6.48 | 281.21 ± 5.92 | 34.15 | 30.00 |
| depletion | sw_ucb | 1605.61 ± 6.58 | 379.20 ± 3.90 | 27.00 | 24.45 |
| depletion | rotting_swa | 1663.67 ± 6.49 | 327.07 ± 5.94 | 29.54 | 20.57 |
| replenishment | random | 2184.04 ± 6.80 | 1376.76 ± 6.89 | 16.65 | 16.59 |
| replenishment | ucb1 | 2560.07 ± 8.05 | 271.67 ± 4.82 | 31.97 | 29.76 |
| replenishment | thompson | 2500.35 ± 12.40 | 262.07 ± 13.97 | 26.60 | 27.52 |
| replenishment | discounted_ucb | 2497.99 ± 6.33 | 597.33 ± 3.90 | 26.66 | 25.62 |
| replenishment | discounted_thompson | 2550.75 ± 7.51 | 368.34 ± 6.51 | 30.82 | 28.89 |
| replenishment | sw_ucb | 2535.99 ± 7.04 | 500.76 ± 4.80 | 28.13 | 26.48 |
| replenishment | rotting_swa | 2431.43 ± 10.04 | 777.86 ± 19.12 | 20.02 | 11.87 |
| mixed_dynamics | random | 1805.85 ± 6.52 | 2119.32 ± 4.74 | 16.69 | 16.83 |
| mixed_dynamics | ucb1 | 3267.39 ± 17.01 | 287.85 ± 30.73 | 67.22 | 100.00 |
| mixed_dynamics | thompson | 3006.30 ± 64.20 | 665.37 ± 88.67 | 56.65 | 93.46 |
| mixed_dynamics | discounted_ucb | 2823.85 ± 6.29 | 799.71 ± 3.90 | 47.97 | 56.52 |
| mixed_dynamics | discounted_thompson | 3229.81 ± 6.21 | 271.48 ± 5.82 | 68.60 | 85.07 |
| mixed_dynamics | sw_ucb | 3014.93 ± 6.50 | 549.85 ± 4.55 | 56.16 | 67.96 |
| mixed_dynamics | rotting_swa | 2163.50 ± 10.45 | 1776.23 ± 9.36 | 11.74 | 0.00 |
| contextual | random | 2457.53 ± 7.72 | 2043.49 ± 3.96 | 16.60 | 16.70 |
| contextual | ucb1 | 4165.17 ± 5.84 | 333.88 ± 4.27 | 77.00 | 89.14 |
| contextual | thompson | 4443.37 ± 5.48 | 56.46 ± 2.22 | 96.08 | 99.30 |
| contextual | discounted_ucb | 3539.06 ± 5.73 | 958.87 ± 3.67 | 46.50 | 47.06 |
| contextual | discounted_thompson | 4294.85 ± 6.34 | 203.82 ± 3.15 | 87.48 | 89.01 |
| contextual | sw_ucb | 3824.19 ± 6.03 | 674.12 ± 4.19 | 59.08 | 48.61 |
| contextual | rotting_swa | 3762.97 ± 4.59 | 735.26 ± 0.18 | 69.97 | 99.99 |

En el cambio, la demora se mide al cierre del primer bloque no solapado de 100 decisiones posteriores al cambio con al menos 80 elecciones del nuevo óptimo. Sliding Window UCB tardó 170 decisiones de media, UCB1 178, Discounted Thompson 203 y Thompson 733. Los cuatro llegaron en 100/100 ensayos. Discounted UCB llegó en solo 16/100, con 100 pasos de media entre esos 16. Random y SWA no llegaron en ningún ensayo. El CSV deja delay vacío cuando no se alcanza el umbral o no aplica.

Con agotamiento, cada política modifica sus futuras oportunidades. El pseudorregret usa el mejor brazo inmediato de su propia trayectoria. Para comparar políticas en ese entorno prioriza la recompensa acumulada. Estos resultados no demuestran transferencia a documentos reales.

## Cómo ampliar el motor

| Si quieres cambiar… | Punto de extensión | Comprobación mínima |
|---|---|---|
| La tarea | Implementa `execute(i)` y pásala a `step`. | Comprueba que cada índice mantiene su significado y devuelve 0 o 1. |
| La estrategia | Amplía `POLICIES` y `Policy.select`. | Compara con Random usando las mismas semillas y presupuesto. |
| El entorno | Amplía `SCENARIOS` y `Simulation.execute`. | Prueba el instante de cambio y la continuidad tras guardar y cargar. |

Para una nueva política con memoria adicional, incluye ese estado en `save` y `load`. Si cambias el número de semillas, recalcula el valor crítico de Student en [benchmark.py](benchmark.py), fijado en 1,984 para 100 ejecuciones.

## Historial de versiones

### v0.3.0 · Recuperación, dinámica mixta y contexto

Rama `version/0.3.0` · [Resultados de v0.3.0](results.csv)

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
