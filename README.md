# AgroMind

Simulador de control y optimización de riego para un cultivo virtual de papa mediante **Aprendizaje por Refuerzo tabular** (**Q-Learning** y **SARSA**), comparado frente a estrategias de referencia (*baselines*).

## Descripción

Cada episodio modela una temporada agrícola de hasta 90 días simulados con dinámica diaria de humedad del suelo, salud, crecimiento, consumo de agua y clima estocástico. El objetivo de los agentes es aprender políticas de riego que maximicen el crecimiento y la supervivencia del cultivo moderando el consumo de agua.

## Estructura del proyecto

```text
.
├── src/
│   ├── __init__.py
│   ├── env.py          # Entorno de simulación AgroMindEnv
│   ├── agents.py       # Baselines y agentes RL (Q-Learning, SARSA)
│   ├── train_eval.py   # Entrenamiento, validación y evaluación
│   └── utils.py        # Persistencia (JSON/NPZ/CSV) y utilidades
├── tests/
│   └── __init__.py
├── outputs/
│   ├── models/         # Tablas Q persistidas (JSON/NPZ)
│   ├── reports/        # Reportes y métricas en CSV
│   └── plots/          # Gráficas de entrenamiento y evaluación
├── app.py              # Interfaz gráfica de usuario
├── requirements.txt
├── .gitignore
└── README.md
```

## Instalación del entorno local

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
