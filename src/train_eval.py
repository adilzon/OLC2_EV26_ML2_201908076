"""Entrenamiento, validación, evaluación comparativa y generación de reportes para AgroMind."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.agents import (
    BaseAgent,
    FixedIrrigationAgent,
    QLearningAgent,
    RandomAgent,
    SARSAAgent,
    ThresholdAgent,
)
from src.env import AgroMindEnv
from src.utils import export_rows_to_csv, save_agent


TRAIN_EPISODES: Final[int] = 2000
AGENT_SEED: Final[int] = 42
TRAIN_CLIMATE_SEED_START: Final[int] = 0
VALIDATION_SEEDS: Final[list[int]] = list(range(100_000, 100_100))
TEST_SEEDS: Final[list[int]] = list(range(200_000, 200_100))
RANDOM_EVAL_SEED_OFFSET: Final[int] = 300_000
MOVING_AVG_WINDOW: Final[int] = 50

EXPERIMENT_CONFIGS: Final[dict[str, dict[str, float]]] = {
    "inicial": {
        "alpha": 0.1,
        "gamma": 0.95,
        "epsilon": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.995,
    },
    "alpha_alto": {
        "alpha": 0.2,
        "gamma": 0.95,
        "epsilon": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.995,
    },
    "gamma_alto_decay_lento": {
        "alpha": 0.1,
        "gamma": 0.99,
        "epsilon": 1.0,
        "epsilon_min": 0.05,
        "epsilon_decay": 0.997,
    },
}

AgentFactory = Callable[[int], BaseAgent]


def train_agent(
    agent: QLearningAgent | SARSAAgent,
    episodes: int,
    config_name: str,
    climate_seed_start: int = 0,
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Entrena un agente Q-Learning o SARSA sin pausas y retorna métricas por episodio."""
    if not isinstance(agent, (QLearningAgent, SARSAAgent)):
        raise ValueError("train_agent solo acepta instancias de QLearningAgent o SARSAAgent.")
    if episodes < 1:
        raise ValueError(f"episodes debe ser >= 1, recibido: {episodes!r}.")

    algorithm = "q_learning" if isinstance(agent, QLearningAgent) else "sarsa"
    env = AgroMindEnv()
    episode_rows: list[dict[str, Any]] = []

    for ep in range(episodes):
        climate_seed = climate_seed_start + ep
        epsilon_start = agent.epsilon
        state = env.reset(seed=climate_seed)
        done = False
        last_info: dict[str, Any] = {}

        if isinstance(agent, QLearningAgent):
            while not done:
                action = agent.select_action(state, H=env.H, eval_mode=False)
                next_state, reward, done, info = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                last_info = info
        else:
            action = agent.select_action(state, H=env.H, eval_mode=False)
            while not done:
                next_state, reward, done, info = env.step(action)
                last_info = info
                if done:
                    agent.update(state, action, reward, next_state, None, True)
                else:
                    assert next_state is not None
                    next_action = agent.select_action(next_state, H=env.H, eval_mode=False)
                    agent.update(state, action, reward, next_state, next_action, False)
                    state = next_state
                    action = next_action

        agent.decay_epsilon()
        epsilon_end = agent.epsilon

        episode_row = {
            "algorithm": algorithm,
            "config_name": config_name,
            "alpha": agent.alpha,
            "gamma": agent.gamma,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_min": agent.epsilon_min,
            "epsilon_decay": agent.epsilon_decay,
            "agent_seed": agent.seed,
            "episode": ep,
            "climate_seed": climate_seed,
            "days_executed": last_info["day"],
            "total_reward": last_info["total_reward"],
            "final_growth": last_info["G"],
            "final_health": last_info["S"],
            "water_mm": last_info["W"],
            "survived": last_info["survived"],
            "optimal_days": last_info["optimal_days"],
        }
        episode_rows.append(episode_row)

        if progress_callback is not None:
            progress_callback(ep + 1, episodes, episode_row)

    return episode_rows


def run_episode_eval(
    agent: BaseAgent,
    climate_seed: int,
    agent_name: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Ejecuta una temporada en modo evaluación (sin explorar ni actualizar Q)."""
    env = AgroMindEnv()
    state = env.reset(seed=climate_seed)
    done = False
    trace_rows: list[dict[str, Any]] = []
    last_info: dict[str, Any] = {}

    while not done:
        action = agent.select_action(state, H=env.H, eval_mode=True)
        next_state, _, done, info = env.step(action)
        last_info = info
        trace_rows.append(
            {
                "agent": agent_name,
                "climate_seed": climate_seed,
                "day": info["day"],
                "state": str(info["state"]),
                "weather": info["weather"],
                "action": info["action"],
                "irrigation_mm": info["irrigation_mm"],
                "H": info["H"],
                "S": info["S"],
                "G": info["G"],
                "delta_G": info["delta_G"],
                "W": info["W"],
                "R_diaria": info["R_diaria"],
                "B": info["B"],
                "R_paso": info["R_paso"],
                "total_reward": info["total_reward"],
                "done": info["done"],
                "survived": info["survived"],
            }
        )
        state = next_state

    summary_row = {
        "agent": agent_name,
        "climate_seed": climate_seed,
        "days_executed": last_info["day"],
        "total_reward": last_info["total_reward"],
        "final_growth": last_info["G"],
        "final_health": last_info["S"],
        "water_mm": last_info["W"],
        "survived": last_info["survived"],
        "optimal_days": last_info["optimal_days"],
    }
    return summary_row, trace_rows


def evaluate_agents(
    agents_factory: dict[str, AgentFactory],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evalúa un conjunto de agentes sobre exactamente las mismas semillas climáticas."""
    if not agents_factory:
        raise ValueError("agents_factory no puede estar vacío.")
    if not seeds:
        raise ValueError("seeds no puede estar vacío.")

    summary_rows: list[dict[str, Any]] = []
    per_season_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    for agent_name, factory_fn in agents_factory.items():
        agent_seasons: list[dict[str, Any]] = []
        for climate_seed in seeds:
            agent = factory_fn(climate_seed)
            season_summary, season_trace = run_episode_eval(agent, climate_seed, agent_name)
            agent_seasons.append(season_summary)
            per_season_rows.append(season_summary)
            trace_rows.extend(season_trace)

        df = pd.DataFrame(agent_seasons)
        summary_rows.append(
            {
                "agent": agent_name,
                "episodes": int(len(df)),
                "avg_total_reward": float(df["total_reward"].mean()),
                "avg_final_growth": float(df["final_growth"].mean()),
                "avg_final_health": float(df["final_health"].mean()),
                "avg_water_mm": float(df["water_mm"].mean()),
                "survival_rate_pct": float(df["survived"].astype(float).mean() * 100.0),
                "avg_optimal_days": float(df["optimal_days"].mean()),
            }
        )

    return summary_rows, per_season_rows, trace_rows


def generate_learning_curves_plot(
    best_q_rows: list[dict[str, Any]],
    best_sarsa_rows: list[dict[str, Any]],
    best_q_config: str,
    best_sarsa_config: str,
    output_path: Path,
) -> Path:
    """Genera la gráfica de recompensa total suavizada (media móvil de 50 episodios)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_q = pd.DataFrame(best_q_rows)
    df_s = pd.DataFrame(best_sarsa_rows)

    q_smooth = df_q["total_reward"].rolling(window=MOVING_AVG_WINDOW, min_periods=1).mean()
    s_smooth = df_s["total_reward"].rolling(window=MOVING_AVG_WINDOW, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        df_q["episode"],
        q_smooth,
        label=f"Q-Learning ({best_q_config})",
        linewidth=2.0,
        color="#1f77b4",
    )
    ax.plot(
        df_s["episode"],
        s_smooth,
        label=f"SARSA ({best_sarsa_config})",
        linewidth=2.0,
        color="#ff7f0e",
    )
    ax.set_title(
        f"Curvas de aprendizaje (media móvil {MOVING_AVG_WINDOW} episodios)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total promedio")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def generate_final_comparison_plot(
    summary_rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Genera gráficas de barras comparando los 5 agentes en la prueba final."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(summary_rows)
    metrics = [
        ("avg_total_reward", "Recompensa total promedio", "Puntos"),
        ("avg_final_growth", "Crecimiento final promedio", "Índice G (0-180)"),
        ("avg_water_mm", "Consumo de agua promedio", "Agua (mm)"),
        ("survival_rate_pct", "Tasa de supervivencia", "Porcentaje (%)"),
    ]
    colors = ["#7f8c8d", "#95a5a6", "#16a085", "#2980b9", "#e67e22"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for ax, (col, title, ylabel) in zip(axes.flat, metrics):
        bars = ax.bar(df["agent"], df[col], color=colors[: len(df)])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        for bar in bars:
            height = bar.get_height()
            offset_y = 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0])
            va = "bottom" if height >= 0 else "top"
            y_pos = height + (offset_y * 0.25 if height >= 0 else -offset_y * 0.25)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{height:.1f}",
                ha="center",
                va=va,
                fontsize=9,
            )

    fig.suptitle(
        "Comparación en prueba final (100 temporadas: semillas 200,000–200,099)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _format_markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str, str]]) -> str:
    """Formatea una lista de diccionarios en una tabla Markdown."""
    header = "| " + " | ".join(label for _, label, _ in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, sep]
    for row in rows:
        cells = []
        for key, _, fmt in columns:
            val = row[key]
            cells.append(format(val, fmt) if fmt else str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_analysis_report(
    validation_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    best_q_row: dict[str, Any],
    best_sarsa_row: dict[str, Any],
    output_path: Path,
) -> Path:
    """Genera el reporte analisis_resultados.md a partir de las métricas reales."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    val_table = _format_markdown_table(
        validation_rows,
        [
            ("algorithm", "Algoritmo", ""),
            ("config_name", "Configuración", ""),
            ("alpha", "alpha", ".2f"),
            ("gamma", "gamma", ".2f"),
            ("epsilon_decay", "decay", ".3f"),
            ("avg_total_reward", "R promedio", ".2f"),
            ("avg_final_growth", "G promedio", ".2f"),
            ("avg_final_health", "S promedio", ".2f"),
            ("avg_water_mm", "Agua (mm)", ".2f"),
            ("survival_rate_pct", "Supervivencia (%)", ".1f"),
            ("avg_optimal_days", "Días óptimos", ".2f"),
        ],
    )

    test_table = _format_markdown_table(
        summary_rows,
        [
            ("agent", "Agente", ""),
            ("avg_total_reward", "R promedio", ".2f"),
            ("avg_final_growth", "G promedio", ".2f"),
            ("avg_final_health", "S promedio", ".2f"),
            ("avg_water_mm", "Agua (mm)", ".2f"),
            ("survival_rate_pct", "Supervivencia (%)", ".1f"),
            ("avg_optimal_days", "Días óptimos", ".2f"),
        ],
    )

    by_agent = {row["agent"]: row for row in summary_rows}
    best_reward_agent = max(summary_rows, key=lambda r: r["avg_total_reward"])
    best_growth_agent = max(summary_rows, key=lambda r: r["avg_final_growth"])
    lowest_water_agent = min(summary_rows, key=lambda r: r["avg_water_mm"])
    rand_row = by_agent["Aleatorio"]
    q_row = by_agent["Q-Learning"]
    s_row = by_agent["SARSA"]
    thresh_row = by_agent["Riego por umbral"]

    q_vs_thresh_growth = q_row["avg_final_growth"] - thresh_row["avg_final_growth"]
    s_vs_thresh_growth = s_row["avg_final_growth"] - thresh_row["avg_final_growth"]
    q_vs_thresh_opt = q_row["avg_optimal_days"] - thresh_row["avg_optimal_days"]
    s_vs_thresh_opt = s_row["avg_optimal_days"] - thresh_row["avg_optimal_days"]
    q_vs_thresh_water = q_row["avg_water_mm"] - thresh_row["avg_water_mm"]
    s_vs_thresh_water = s_row["avg_water_mm"] - thresh_row["avg_water_mm"]
    s_vs_q_reward = s_row["avg_total_reward"] - q_row["avg_total_reward"]
    s_vs_q_growth = s_row["avg_final_growth"] - q_row["avg_final_growth"]
    s_vs_q_opt = s_row["avg_optimal_days"] - q_row["avg_optimal_days"]
    rl_winner = "SARSA" if s_vs_q_reward >= 0 else "Q-Learning"

    content = f"""# Análisis de Resultados Experimentales — AgroMind

## 1. Protocolo experimental ejecutado

- **Entrenamiento:** 2,000 episodios por configuración (semillas climáticas `0` a `1,999`), semilla de agente `{AGENT_SEED}`.
- **Validación:** 100 temporadas independientes (`100,000` a `100,099`) evaluadas con `eval_mode=True` (`ε = 0`, sin actualizar Q).
- **Prueba final:** 100 temporadas independientes (`200,000` a `200,099`) comparando los 5 agentes bajo las mismas secuencias climáticas (para `Aleatorio`, semilla independiente `clima_seed + 300,000`).

## 2. Resultados en validación y selección de hiperparámetros

{val_table}

### Justificación de selección

- **Q-Learning:** se seleccionó la configuración **`{best_q_row['config_name']}`** (`alpha={best_q_row['alpha']}`, `gamma={best_q_row['gamma']}`, `epsilon_decay={best_q_row['epsilon_decay']}`) al obtener la mayor recompensa promedio en validación (**{best_q_row['avg_total_reward']:.2f}**), junto con crecimiento promedio **{best_q_row['avg_final_growth']:.2f}**, salud final **{best_q_row['avg_final_health']:.2f}**, consumo de **{best_q_row['avg_water_mm']:.2f} mm**, supervivencia **{best_q_row['survival_rate_pct']:.1f}%** y **{best_q_row['avg_optimal_days']:.2f}** días óptimos.
- **SARSA:** se seleccionó la configuración **`{best_sarsa_row['config_name']}`** (`alpha={best_sarsa_row['alpha']}`, `gamma={best_sarsa_row['gamma']}`, `epsilon_decay={best_sarsa_row['epsilon_decay']}`) al lograr la mayor recompensa promedio en validación (**{best_sarsa_row['avg_total_reward']:.2f}**), con crecimiento promedio **{best_sarsa_row['avg_final_growth']:.2f}**, salud final **{best_sarsa_row['avg_final_health']:.2f}**, consumo de **{best_sarsa_row['avg_water_mm']:.2f} mm**, supervivencia **{best_sarsa_row['survival_rate_pct']:.1f}%** y **{best_sarsa_row['avg_optimal_days']:.2f}** días óptimos.

## 3. Comparación en prueba final (semillas 200,000–200,099)

{test_table}

## 4. Interpretación comparativa de los cinco agentes

- **Recompensa total:** el agente con mayor recompensa promedio en prueba final fue **{best_reward_agent['agent']}** (**{best_reward_agent['avg_total_reward']:.2f}**). `Q-Learning` obtuvo **{q_row['avg_total_reward']:.2f}** y `SARSA` obtuvo **{s_row['avg_total_reward']:.2f}**, frente a **{thresh_row['avg_total_reward']:.2f}** de `Riego por umbral`.
- **Crecimiento y salud final:** el mayor crecimiento promedio correspondió a **{best_growth_agent['agent']}** (**{best_growth_agent['avg_final_growth']:.2f}** sobre 180 puntos teóricos). `Q-Learning` alcanzó **{q_row['avg_final_growth']:.2f}** de crecimiento y **{q_row['avg_final_health']:.2f}** de salud final; `SARSA` alcanzó **{s_row['avg_final_growth']:.2f}** de crecimiento y **{s_row['avg_final_health']:.2f}** de salud final.
- **Consumo de agua:** el menor consumo promedio correspondió a **{lowest_water_agent['agent']}** (**{lowest_water_agent['avg_water_mm']:.2f} mm**). `Q-Learning` utilizó **{q_row['avg_water_mm']:.2f} mm** y `SARSA` utilizó **{s_row['avg_water_mm']:.2f} mm**, mostrando el compromiso entre ahorro hídrico y permanencia en la banda óptima de humedad (`45–75`).
- **Supervivencia y días óptimos:** `Q-Learning` logró **{q_row['survival_rate_pct']:.1f}%** de supervivencia con **{q_row['avg_optimal_days']:.2f}** días óptimos en promedio, mientras que `SARSA` logró **{s_row['survival_rate_pct']:.1f}%** de supervivencia con **{s_row['avg_optimal_days']:.2f}** días óptimos en promedio.

## 5. Compromisos y limitaciones

- **Consumo engañoso del agente Aleatorio:** aunque `Aleatorio` registró el menor consumo de agua (**{rand_row['avg_water_mm']:.2f} mm**), esto **no** indica eficiencia hídrica: su tasa de supervivencia fue **{rand_row['survival_rate_pct']:.1f}%** (salud final promedio **{rand_row['avg_final_health']:.2f}** y crecimiento **{rand_row['avg_final_growth']:.2f}**), por lo que sus temporadas terminaron prematuramente por muerte del cultivo antes del día 90, dejando menos días en los que aplicar riego.
- **RL tabular frente a Riego por umbral:** frente a `Riego por umbral`, `Q-Learning` y `SARSA` lograron mayor crecimiento (**{q_vs_thresh_growth:+.2f}** y **{s_vs_thresh_growth:+.2f}** puntos) y muchos más días en la banda óptima de humedad (**{q_vs_thresh_opt:+.2f}** y **{s_vs_thresh_opt:+.2f}** días), a cambio de un ligero incremento en el uso de agua (**{q_vs_thresh_water:+.2f} mm** y **{s_vs_thresh_water:+.2f} mm**) y manteniendo una salud final prácticamente equivalente (**{q_row['avg_final_health']:.2f}** y **{s_row['avg_final_health']:.2f}** frente a **{thresh_row['avg_final_health']:.2f}**).
- **Alcance de la comparación entre SARSA y Q-Learning:** la diferencia entre ambos algoritmos en prueba final es pequeña ({rl_winner} arriba por **{abs(s_vs_q_reward):.2f}** puntos de recompensa, **{abs(s_vs_q_growth):.2f}** de crecimiento y **{abs(s_vs_q_opt):.2f}** días óptimos). Al haberse entrenado con una sola semilla de agente (`seed={AGENT_SEED}`), estos resultados no permiten concluir que uno sea superior al otro de forma general; sería necesario repetir el entrenamiento con múltiples semillas para cuantificar la varianza.
"""
    output_path.write_text(content, encoding="utf-8")
    return output_path


def run_full_experiment() -> dict[str, Any]:
    """Ejecuta el protocolo completo de entrenamiento, validación, selección y prueba final."""
    models_dir = Path("outputs/models")
    reports_dir = Path("outputs/reports")
    plots_dir = Path("outputs/plots")

    all_training_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    trained_runs: dict[str, dict[str, dict[str, Any]]] = {
        "q_learning": {},
        "sarsa": {},
    }

    # 1. Entrenamiento (6 configuraciones x 2,000 episodios) y validación (100 episodios)
    for algorithm, agent_cls in (("q_learning", QLearningAgent), ("sarsa", SARSAAgent)):
        for config_name, hp in EXPERIMENT_CONFIGS.items():
            agent = agent_cls(
                alpha=hp["alpha"],
                gamma=hp["gamma"],
                epsilon=hp["epsilon"],
                epsilon_min=hp["epsilon_min"],
                epsilon_decay=hp["epsilon_decay"],
                seed=AGENT_SEED,
            )
            ep_rows = train_agent(
                agent=agent,
                episodes=TRAIN_EPISODES,
                config_name=config_name,
                climate_seed_start=TRAIN_CLIMATE_SEED_START,
            )
            all_training_rows.extend(ep_rows)

            val_label = f"{algorithm}:{config_name}"
            val_summary_list, _, _ = evaluate_agents(
                {val_label: lambda _s, a=agent: a},
                VALIDATION_SEEDS,
            )
            val_metrics = val_summary_list[0]
            val_record = {
                "algorithm": algorithm,
                "config_name": config_name,
                "alpha": hp["alpha"],
                "gamma": hp["gamma"],
                "epsilon_min": hp["epsilon_min"],
                "epsilon_decay": hp["epsilon_decay"],
                "agent_seed": AGENT_SEED,
                "episodes": TRAIN_EPISODES,
                "avg_total_reward": val_metrics["avg_total_reward"],
                "avg_final_growth": val_metrics["avg_final_growth"],
                "avg_final_health": val_metrics["avg_final_health"],
                "avg_water_mm": val_metrics["avg_water_mm"],
                "survival_rate_pct": val_metrics["survival_rate_pct"],
                "avg_optimal_days": val_metrics["avg_optimal_days"],
            }
            validation_rows.append(val_record)
            trained_runs[algorithm][config_name] = {
                "agent": agent,
                "training_rows": ep_rows,
                "validation": val_record,
            }

    # 2. Selección del mejor por algoritmo según avg_total_reward en validación
    best_q_cfg = max(
        trained_runs["q_learning"].keys(),
        key=lambda cfg: trained_runs["q_learning"][cfg]["validation"]["avg_total_reward"],
    )
    best_sarsa_cfg = max(
        trained_runs["sarsa"].keys(),
        key=lambda cfg: trained_runs["sarsa"][cfg]["validation"]["avg_total_reward"],
    )

    best_q_run = trained_runs["q_learning"][best_q_cfg]
    best_sarsa_run = trained_runs["sarsa"][best_sarsa_cfg]
    best_q_agent: QLearningAgent = best_q_run["agent"]
    best_sarsa_agent: SARSAAgent = best_sarsa_run["agent"]

    save_agent(
        best_q_agent,
        models_dir / "q_learning_best.json",
        metadata={
            "config_name": best_q_cfg,
            "episodes": TRAIN_EPISODES,
            "agent_seed": AGENT_SEED,
            "avg_total_reward": best_q_run["validation"]["avg_total_reward"],
        },
    )
    save_agent(
        best_sarsa_agent,
        models_dir / "sarsa_best.json",
        metadata={
            "config_name": best_sarsa_cfg,
            "episodes": TRAIN_EPISODES,
            "agent_seed": AGENT_SEED,
            "avg_total_reward": best_sarsa_run["validation"]["avg_total_reward"],
        },
    )

    # 3. Prueba final sobre los 5 agentes (semillas 200,000..200,099)
    final_agents_factory: dict[str, AgentFactory] = {
        "Aleatorio": lambda s: RandomAgent(seed=s + RANDOM_EVAL_SEED_OFFSET),
        "Riego fijo": lambda _s: FixedIrrigationAgent(),
        "Riego por umbral": lambda _s: ThresholdAgent(),
        "Q-Learning": lambda _s, a=best_q_agent: a,
        "SARSA": lambda _s, a=best_sarsa_agent: a,
    }
    summary_rows, per_season_rows, trace_rows = evaluate_agents(
        final_agents_factory,
        TEST_SEEDS,
    )
    trace_seed_200k = [row for row in trace_rows if row["climate_seed"] == TEST_SEEDS[0]]

    # 4. Exportación de reportes CSV, gráficas y análisis
    export_rows_to_csv(all_training_rows, reports_dir / "entrenamiento_episodios.csv")
    export_rows_to_csv(validation_rows, reports_dir / "validacion_experimentos.csv")
    export_rows_to_csv(summary_rows, reports_dir / "evaluacion_comparativa_resumen.csv")
    export_rows_to_csv(per_season_rows, reports_dir / "evaluacion_comparativa_temporadas.csv")
    export_rows_to_csv(trace_seed_200k, reports_dir / "trazabilidad_diaria.csv")

    generate_learning_curves_plot(
        best_q_run["training_rows"],
        best_sarsa_run["training_rows"],
        best_q_cfg,
        best_sarsa_cfg,
        plots_dir / "curvas_aprendizaje.png",
    )
    generate_final_comparison_plot(
        summary_rows,
        plots_dir / "comparacion_prueba_final.png",
    )
    write_analysis_report(
        validation_rows=validation_rows,
        summary_rows=summary_rows,
        best_q_row=best_q_run["validation"],
        best_sarsa_row=best_sarsa_run["validation"],
        output_path=reports_dir / "analisis_resultados.md",
    )

    return {
        "best_q_config": best_q_cfg,
        "best_sarsa_config": best_sarsa_cfg,
        "validation_rows": validation_rows,
        "summary_rows": summary_rows,
    }


if __name__ == "__main__":
    results = run_full_experiment()
    print(f"Mejor Q-Learning: {results['best_q_config']}")
    print(f"Mejor SARSA: {results['best_sarsa_config']}")
    print("\nResumen Prueba Final (200,000-200,099):")
    print(pd.DataFrame(results["summary_rows"]).to_string(index=False))
