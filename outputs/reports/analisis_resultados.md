# Análisis de Resultados Experimentales — AgroMind

## 1. Protocolo experimental ejecutado

- **Entrenamiento:** 2,000 episodios por configuración (semillas climáticas `0` a `1,999`), semilla de agente `42`.
- **Validación:** 100 temporadas independientes (`100,000` a `100,099`) evaluadas con `eval_mode=True` (`ε = 0`, sin actualizar Q).
- **Prueba final:** 100 temporadas independientes (`200,000` a `200,099`) comparando los 5 agentes bajo las mismas secuencias climáticas (para `Aleatorio`, semilla independiente `clima_seed + 300,000`).

## 2. Resultados en validación y selección de hiperparámetros

| Algoritmo | Configuración | alpha | gamma | decay | R promedio | G promedio | S promedio | Agua (mm) | Supervivencia (%) | Días óptimos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| q_learning | inicial | 0.10 | 0.95 | 0.995 | 474.28 | 172.50 | 99.94 | 369.40 | 100.0 | 82.83 |
| q_learning | alpha_alto | 0.20 | 0.95 | 0.995 | 457.42 | 168.84 | 99.54 | 387.30 | 100.0 | 79.22 |
| q_learning | gamma_alto_decay_lento | 0.10 | 0.99 | 0.997 | 403.75 | 152.38 | 100.00 | 361.45 | 100.0 | 64.23 |
| sarsa | inicial | 0.10 | 0.95 | 0.995 | 479.00 | 173.80 | 99.94 | 369.75 | 100.0 | 83.96 |
| sarsa | alpha_alto | 0.20 | 0.95 | 0.995 | 440.91 | 162.17 | 100.00 | 363.05 | 100.0 | 72.18 |
| sarsa | gamma_alto_decay_lento | 0.10 | 0.99 | 0.997 | 475.97 | 173.00 | 99.94 | 370.35 | 100.0 | 83.30 |

### Justificación de selección

- **Q-Learning:** se seleccionó la configuración **`inicial`** (`alpha=0.1`, `gamma=0.95`, `epsilon_decay=0.995`) al obtener la mayor recompensa promedio en validación (**474.28**), junto con crecimiento promedio **172.50**, salud final **99.94**, consumo de **369.40 mm**, supervivencia **100.0%** y **82.83** días óptimos.
- **SARSA:** se seleccionó la configuración **`inicial`** (`alpha=0.1`, `gamma=0.95`, `epsilon_decay=0.995`) al lograr la mayor recompensa promedio en validación (**479.00**), con crecimiento promedio **173.80**, salud final **99.94**, consumo de **369.75 mm**, supervivencia **100.0%** y **83.96** días óptimos.

## 3. Comparación en prueba final (semillas 200,000–200,099)

| Agente | R promedio | G promedio | S promedio | Agua (mm) | Supervivencia (%) | Días óptimos |
| --- | --- | --- | --- | --- | --- | --- |
| Aleatorio | -185.47 | 22.83 | 0.00 | 249.45 | 0.0 | 7.60 |
| Riego fijo | -18.47 | 72.65 | 19.28 | 319.95 | 28.0 | 27.16 |
| Riego por umbral | 378.30 | 143.32 | 100.00 | 361.90 | 100.0 | 53.32 |
| Q-Learning | 472.57 | 172.27 | 99.88 | 371.70 | 100.0 | 82.76 |
| SARSA | 476.76 | 173.33 | 99.78 | 371.50 | 100.0 | 83.51 |

## 4. Interpretación comparativa de los cinco agentes

- **Recompensa total:** el agente con mayor recompensa promedio en prueba final fue **SARSA** (**476.76**). `Q-Learning` obtuvo **472.57** y `SARSA` obtuvo **476.76**, frente a **378.30** de `Riego por umbral`.
- **Crecimiento y salud final:** el mayor crecimiento promedio correspondió a **SARSA** (**173.33** sobre 180 puntos teóricos). `Q-Learning` alcanzó **172.27** de crecimiento y **99.88** de salud final; `SARSA` alcanzó **173.33** de crecimiento y **99.78** de salud final.
- **Consumo de agua:** el menor consumo promedio correspondió a **Aleatorio** (**249.45 mm**). `Q-Learning` utilizó **371.70 mm** y `SARSA` utilizó **371.50 mm**, mostrando el compromiso entre ahorro hídrico y permanencia en la banda óptima de humedad (`45–75`).
- **Supervivencia y días óptimos:** `Q-Learning` logró **100.0%** de supervivencia con **82.76** días óptimos en promedio, mientras que `SARSA` logró **100.0%** de supervivencia con **83.51** días óptimos en promedio.

## 5. Compromisos y limitaciones

- **Consumo engañoso del agente Aleatorio:** aunque `Aleatorio` registró el menor consumo de agua (**249.45 mm**), esto **no** indica eficiencia hídrica: su tasa de supervivencia fue **0.0%** (salud final promedio **0.00** y crecimiento **22.83**), por lo que sus temporadas terminaron prematuramente por muerte del cultivo antes del día 90, dejando menos días en los que aplicar riego.
- **RL tabular frente a Riego por umbral:** frente a `Riego por umbral`, `Q-Learning` y `SARSA` lograron mayor crecimiento (**+28.95** y **+30.01** puntos) y muchos más días en la banda óptima de humedad (**+29.44** y **+30.19** días), a cambio de un ligero incremento en el uso de agua (**+9.80 mm** y **+9.60 mm**) y manteniendo una salud final prácticamente equivalente (**99.88** y **99.78** frente a **100.00**).
- **Alcance de la comparación entre SARSA y Q-Learning:** la diferencia entre ambos algoritmos en prueba final es pequeña (SARSA arriba por **4.19** puntos de recompensa, **1.06** de crecimiento y **0.75** días óptimos). Al haberse entrenado con una sola semilla de agente (`seed=42`), estos resultados no permiten concluir que uno sea superior al otro de forma general; sería necesario repetir el entrenamiento con múltiples semillas para cuantificar la varianza.
