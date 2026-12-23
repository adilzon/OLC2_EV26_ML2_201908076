"""Interfaz gráfica en Streamlit para entrenamiento, simulación y comparación de AgroMind."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import tempfile
from typing import Any, Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.agents import (
    BaseAgent,
    FixedIrrigationAgent,
    QLearningAgent,
    RandomAgent,
    SARSAAgent,
    ThresholdAgent,
)
from src.env import (
    ACTION_NAMES,
    MAX_DAYS,
    WEATHER_TABLE,
    AgroMindEnv,
    get_phase,
)
from src.train_eval import (
    MOVING_AVG_WINDOW,
    RANDOM_EVAL_SEED_OFFSET,
    TEST_SEEDS,
    evaluate_agents,
    train_agent,
)
from src.utils import load_agent, save_agent


MODELS_DIR: Final[Path] = Path("outputs/models")
PROTECTED_MODEL_FILENAMES: Final[frozenset[str]] = frozenset(
    {"q_learning_best.json", "sarsa_best.json"}
)
SIMULATION_AGENT_OPTIONS: Final[tuple[str, ...]] = (
    "Aleatorio",
    "Riego fijo",
    "Riego por umbral",
    "Q-Learning",
    "SARSA",
)
PHASE_NAMES: Final[dict[int, str]] = {
    0: "Temprana (1–30)",
    1: "Media (31–60)",
    2: "Tardía (61–90)",
}
MAX_THEORETICAL_GROWTH: Final[float] = 180.0


def save_trained_agent_safe(
    agent: QLearningAgent | SARSAAgent,
    filepath: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Guarda un agente entrenado impidiendo sobrescribir los modelos oficiales *_best.json."""
    target = Path(filepath)
    if target.name in PROTECTED_MODEL_FILENAMES:
        raise ValueError(
            f"No se permite sobrescribir '{target.name}'. Elige otro nombre de archivo."
        )
    return save_agent(agent, target, metadata=metadata)


def build_simulation_agent(
    agent_option: str,
    climate_seed: int,
    loaded_agent: BaseAgent | None = None,
) -> BaseAgent:
    """Construye o valida el agente seleccionado para una temporada de simulación."""
    if agent_option == "Aleatorio":
        return RandomAgent(seed=climate_seed + RANDOM_EVAL_SEED_OFFSET)
    if agent_option == "Riego fijo":
        return FixedIrrigationAgent()
    if agent_option == "Riego por umbral":
        return ThresholdAgent()
    if agent_option == "Q-Learning":
        if not isinstance(loaded_agent, QLearningAgent):
            raise ValueError("Debe cargar un modelo Q-Learning válido desde JSON.")
        return loaded_agent
    if agent_option == "SARSA":
        if not isinstance(loaded_agent, SARSAAgent):
            raise ValueError("Debe cargar un modelo SARSA válido desde JSON.")
        return loaded_agent
    raise ValueError(f"Agente desconocido: {agent_option!r}.")


def create_simulation_state(
    agent: BaseAgent,
    agent_name: str,
    climate_seed: int,
) -> dict[str, Any]:
    """Inicializa el estado de simulación diaria para guardar en st.session_state."""
    env = AgroMindEnv()
    initial_state = env.reset(seed=climate_seed)
    return {
        "env": env,
        "agent": agent,
        "agent_name": agent_name,
        "climate_seed": climate_seed,
        "current_state": initial_state,
        "trace_rows": [],
        "last_step": None,
        "done": False,
        "survived": False,
    }


def step_simulation(sim_state: dict[str, Any]) -> dict[str, Any]:
    """Ejecuta un único día de simulación en modo evaluación (sin modificar Q)."""
    env: AgroMindEnv = sim_state["env"]
    if sim_state["done"] or env.done:
        raise RuntimeError(
            "La temporada ya finalizó. Presione 'Reiniciar' para iniciar una nueva."
        )

    agent: BaseAgent = sim_state["agent"]
    current_state = sim_state["current_state"]
    action = agent.select_action(current_state, H=env.H, eval_mode=True)
    next_state, _, done, info = env.step(action)

    trace_row = {
        "agent": sim_state["agent_name"],
        "climate_seed": sim_state["climate_seed"],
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
    sim_state["trace_rows"].append(trace_row)
    sim_state["last_step"] = trace_row
    sim_state["current_state"] = next_state
    sim_state["done"] = bool(done)
    sim_state["survived"] = bool(info["survived"])
    return sim_state


def run_full_simulation(sim_state: dict[str, Any]) -> dict[str, Any]:
    """Completa todos los días restantes de la temporada activa en modo evaluación."""
    if sim_state["done"] or sim_state["env"].done:
        raise RuntimeError(
            "La temporada ya finalizó. Presione 'Reiniciar' para iniciar una nueva."
        )
    while not sim_state["done"]:
        step_simulation(sim_state)
    return sim_state


def rows_to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    """Convierte una lista de diccionarios homogéneos en bytes CSV UTF-8."""
    if not rows:
        return b""
    buffer = io.StringIO()
    fieldnames = list(rows[0].keys())
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def compute_crop_scale(growth: float) -> float:
    """Calcula la proporción de crecimiento [0.0, 1.0] respecto al máximo teórico (180)."""
    return min(1.0, max(0.0, float(growth) / MAX_THEORETICAL_GROWTH))


def render_crop_svg(
    growth: float,
    health: int,
    humidity: int,
    weather_code: int,
    done: bool,
    survived: bool,
) -> str:
    """Genera una ilustración SVG estilo voxel donde el cultivo escala con el crecimiento G."""
    scale = compute_crop_scale(growth)
    stem_height = int(14 + scale * 78)  # 14 px (brote) a 92 px (planta completa)
    canopy_half_w = int(14 + scale * 46)
    canopy_h = int(12 + scale * 32)  # 12 px a 44 px
    soil_top_y = 195
    stem_top_y = soil_top_y - stem_height  # mínimo 103 px; tope del follaje >= 63 px

    if health == 0 or (done and not survived):
        leaf_main = "#8c6d46"
        leaf_dark = "#664d30"
        stem_color = "#6b5539"
    elif health >= 70:
        leaf_main = "#3a9d23"
        leaf_dark = "#277316"
        stem_color = "#4f8a27"
    elif health >= 40:
        leaf_main = "#78a82e"
        leaf_dark = "#567d1d"
        stem_color = "#67852b"
    else:
        leaf_main = "#b59d31"
        leaf_dark = "#877320"
        stem_color = "#7a6d29"

    if humidity < 30:
        soil_color = "#c29b61"
    elif humidity <= 75:
        soil_color = "#6e4726"
    else:
        soil_color = "#3e2b1d"

    if weather_code == 0:
        sky_color = "#bfe6ff"
        weather_svg = '<circle cx="272" cy="78" r="18" fill="#ffd43b" stroke="#f08c00" stroke-width="3"/>'
    elif weather_code == 1:
        sky_color = "#cfd8dc"
        weather_svg = (
            '<rect x="225" y="68" width="68" height="22" rx="10" fill="#eceff1"/>'
            '<rect x="240" y="59" width="38" height="18" rx="8" fill="#ffffff"/>'
        )
    elif weather_code == 2:
        sky_color = "#b0c4de"
        weather_svg = (
            '<rect x="225" y="62" width="68" height="20" rx="9" fill="#90a4ae"/>'
            '<line x1="237" y1="87" x2="232" y2="103" stroke="#1e88e5" stroke-width="2.5"/>'
            '<line x1="258" y1="87" x2="253" y2="103" stroke="#1e88e5" stroke-width="2.5"/>'
            '<line x1="279" y1="87" x2="274" y2="103" stroke="#1e88e5" stroke-width="2.5"/>'
        )
    else:
        sky_color = "#8fa3b8"
        weather_svg = (
            '<rect x="220" y="60" width="76" height="22" rx="9" fill="#607d8b"/>'
            '<line x1="232" y1="86" x2="225" y2="110" stroke="#1565c0" stroke-width="3"/>'
            '<line x1="247" y1="86" x2="240" y2="110" stroke="#1565c0" stroke-width="3"/>'
            '<line x1="262" y1="86" x2="255" y2="110" stroke="#1565c0" stroke-width="3"/>'
            '<line x1="277" y1="86" x2="270" y2="110" stroke="#1565c0" stroke-width="3"/>'
        )

    tuber_r = int(3 + scale * 8)
    tubers_svg = ""
    if growth >= 10:
        tubers_svg += f'<ellipse cx="142" cy="218" rx="{tuber_r + 2}" ry="{tuber_r}" fill="#d4a359" stroke="#8d6229" stroke-width="1.5"/>'
    if growth >= 50:
        tubers_svg += f'<ellipse cx="178" cy="222" rx="{tuber_r + 3}" ry="{tuber_r}" fill="#e0b263" stroke="#8d6229" stroke-width="1.5"/>'
    if growth >= 100:
        tubers_svg += f'<ellipse cx="160" cy="232" rx="{tuber_r + 2}" ry="{tuber_r}" fill="#c99648" stroke="#8d6229" stroke-width="1.5"/>'

    flowers_svg = ""
    if scale >= 0.55 and health >= 40:
        flowers_svg = (
            f'<rect x="{160 - canopy_half_w // 2}" y="{stem_top_y - 4}" width="8" height="8" fill="#fff59d"/>'
            f'<rect x="{160 + canopy_half_w // 3}" y="{stem_top_y + 4}" width="8" height="8" fill="#ffffff"/>'
        )

    cx = 160
    return f"""
    <svg viewBox="0 0 320 255" width="100%" style="max-width: 380px; border-radius: 10px; border: 1px solid #d0d7de;">
      <rect x="0" y="0" width="320" height="{soil_top_y}" fill="{sky_color}"/>
      <rect x="0" y="0" width="320" height="50" fill="#ffffff" fill-opacity="0.72"/>
      {weather_svg}
      <rect x="0" y="{soil_top_y}" width="320" height="10" fill="#4f772d"/>
      <rect x="0" y="{soil_top_y + 10}" width="320" height="50" fill="{soil_color}"/>
      {tubers_svg}
      <rect x="{cx - 5}" y="{stem_top_y}" width="10" height="{stem_height}" fill="{stem_color}"/>
      <rect x="{cx - canopy_half_w}" y="{stem_top_y - canopy_h // 2}" width="{canopy_half_w * 2}" height="{canopy_h}" rx="3" fill="{leaf_main}"/>
      <rect x="{cx - int(canopy_half_w * 0.7)}" y="{stem_top_y - canopy_h + 4}" width="{int(canopy_half_w * 1.4)}" height="{int(canopy_h * 0.65)}" rx="3" fill="{leaf_dark}"/>
      {flowers_svg}
      <text x="12" y="21" font-family="sans-serif" font-size="12" font-weight="bold" fill="#1f2937">
        Crecimiento G: {growth:.1f} / 180 ({scale * 100:.1f}%)
      </text>
      <text x="12" y="39" font-family="sans-serif" font-size="11" fill="#374151">
        Humedad: {humidity}% · Salud: {health}%
      </text>
    </svg>
    """


def _list_saved_models() -> list[Path]:
    """Lista los archivos JSON disponibles en outputs/models/."""
    if not MODELS_DIR.exists():
        return []
    return sorted(MODELS_DIR.glob("*.json"))


def _build_training_curve_figure(
    episode_rows: list[dict[str, Any]],
    algorithm_label: str,
    config_name: str,
) -> plt.Figure:
    """Construye la figura Matplotlib con recompensa por episodio y media móvil."""
    df = pd.DataFrame(episode_rows)
    smooth = df["total_reward"].rolling(window=MOVING_AVG_WINDOW, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.plot(df["episode"], df["total_reward"], alpha=0.25, color="#64748b", label="Recompensa diaria")
    ax.plot(
        df["episode"],
        smooth,
        color="#2563eb",
        linewidth=2.0,
        label=f"Media móvil ({MOVING_AVG_WINDOW} ep.)",
    )
    ax.set_title(f"Curva de entrenamiento — {algorithm_label} ({config_name})")
    ax.set_xlabel("Episodio")
    ax.set_ylabel("Recompensa total")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    return fig


def _build_comparison_figure(summary_rows: list[dict[str, Any]]) -> plt.Figure:
    """Construye gráfica de barras comparativa de los 5 agentes para Streamlit."""
    df = pd.DataFrame(summary_rows)
    metrics = [
        ("avg_total_reward", "Recompensa total promedio", "Puntos"),
        ("avg_final_growth", "Crecimiento final promedio", "Índice G (0-180)"),
        ("avg_water_mm", "Consumo de agua promedio", "Agua (mm)"),
        ("survival_rate_pct", "Tasa de supervivencia", "Porcentaje (%)"),
    ]
    colors = ["#7f8c8d", "#95a5a6", "#16a085", "#2980b9", "#e67e22"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    for ax, (col, title, ylabel) in zip(axes.flat, metrics):
        bars = ax.bar(df["agent"], df[col], color=colors[: len(df)])
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar in bars:
            height = bar.get_height()
            span = max(1.0, ax.get_ylim()[1] - ax.get_ylim()[0])
            va = "bottom" if height >= 0 else "top"
            y_pos = height + (0.015 * span if height >= 0 else -0.015 * span)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{height:.1f}",
                ha="center",
                va=va,
                fontsize=9,
            )

    fig.suptitle(
        "Comparación en prueba final (semillas 200,000–200,099)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _load_agent_from_uploaded_bytes(raw_bytes: bytes) -> tuple[QLearningAgent | SARSAAgent, dict[str, Any]]:
    """Valida y carga un agente desde bytes JSON subidos en Streamlit usando load_agent."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        return load_agent(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _render_training_tab() -> None:
    """Renderiza la pestaña de entrenamiento sin animación y exportación."""
    st.subheader("Entrenamiento de agentes RL tabulares")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        algo_choice = st.selectbox("Algoritmo", ("Q-Learning", "SARSA"), key="train_algo")
        config_name = st.text_input("Nombre de configuración", value="personalizada", key="train_cfg")
    with col2:
        alpha = st.number_input("alpha (tasa de aprendizaje)", min_value=0.01, max_value=1.0, value=0.10, step=0.01, format="%.2f")
        gamma = st.number_input("gamma (descuento)", min_value=0.0, max_value=1.0, value=0.95, step=0.01, format="%.2f")
    with col3:
        epsilon = st.number_input("epsilon inicial", min_value=0.0, max_value=1.0, value=1.00, step=0.05, format="%.2f")
        epsilon_min = st.number_input("epsilon mínimo", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.2f")
    with col4:
        epsilon_decay = st.number_input("epsilon decay", min_value=0.800, max_value=1.000, value=0.995, step=0.001, format="%.3f")
        agent_seed = int(st.number_input("Semilla del agente", min_value=0, value=42, step=1))

    col_ep, col_seed = st.columns(2)
    with col_ep:
        episodes = int(st.number_input("Episodios", min_value=1, max_value=20_000, value=2000, step=100))
    with col_seed:
        climate_seed_start = int(st.number_input("Semilla climática inicial", min_value=0, value=0, step=1))

    if st.button("Iniciar entrenamiento", type="primary"):
        agent_cls = QLearningAgent if algo_choice == "Q-Learning" else SARSAAgent
        agent = agent_cls(
            alpha=float(alpha),
            gamma=float(gamma),
            epsilon=float(epsilon),
            epsilon_min=float(epsilon_min),
            epsilon_decay=float(epsilon_decay),
            seed=agent_seed,
        )

        progress_bar = st.progress(0)
        status_text = st.empty()
        update_every = max(1, episodes // 100)

        def on_progress(ep_done: int, total_eps: int, row: dict[str, Any]) -> None:
            if ep_done % update_every == 0 or ep_done == total_eps:
                progress_bar.progress(int(ep_done * 100 / total_eps))
                status_text.text(
                    f"Episodio {ep_done}/{total_eps} · Recompensa: {row['total_reward']:.1f} · ε: {row['epsilon_end']:.4f}"
                )

        episode_rows = train_agent(
            agent=agent,
            episodes=episodes,
            config_name=config_name.strip() or "personalizada",
            climate_seed_start=climate_seed_start,
            progress_callback=on_progress,
        )
        st.session_state["trained_result"] = {
            "agent": agent,
            "algorithm_label": algo_choice,
            "config_name": config_name.strip() or "personalizada",
            "episodes": episodes,
            "episode_rows": episode_rows,
        }
        st.success(f"Entrenamiento finalizado ({episodes} episodios de {algo_choice}).")

    trained = st.session_state.get("trained_result")
    if trained:
        rows = trained["episode_rows"]
        df_ep = pd.DataFrame(rows)
        tail = df_ep.tail(min(100, len(df_ep)))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Recompensa prom. (últ. 100)", f"{tail['total_reward'].mean():.2f}")
        m2.metric("Crecimiento prom. (últ. 100)", f"{tail['final_growth'].mean():.2f}")
        m3.metric("Supervivencia (últ. 100)", f"{tail['survived'].mean() * 100:.1f}%")
        m4.metric("ε final", f"{trained['agent'].epsilon:.4f}")

        fig = _build_training_curve_figure(
            rows,
            trained["algorithm_label"],
            trained["config_name"],
        )
        st.pyplot(fig)
        plt.close(fig)

        algo_slug = "q_learning" if isinstance(trained["agent"], QLearningAgent) else "sarsa"
        default_filename = f"{algo_slug}_{trained['config_name']}_seed{trained['agent'].seed}.json"

        st.markdown("#### Guardar modelo y exportar CSV")
        save_col, dl_col = st.columns([2, 1])
        with save_col:
            target_filename = st.text_input(
                "Nombre del archivo JSON en outputs/models/ (no sobrescribir *_best.json)",
                value=default_filename,
                key="save_model_filename",
            )
            if st.button("Guardar agente entrenado en JSON"):
                try:
                    saved_path = save_trained_agent_safe(
                        trained["agent"],
                        MODELS_DIR / Path(target_filename).name,
                        metadata={
                            "config_name": trained["config_name"],
                            "episodes": trained["episodes"],
                            "agent_seed": trained["agent"].seed,
                            "avg_total_reward_last_100": float(tail["total_reward"].mean()),
                        },
                    )
                    st.success(f"Agente guardado en `{saved_path.as_posix()}`.")
                except ValueError as exc:
                    st.error(str(exc))

        with dl_col:
            st.download_button(
                label="Descargar CSV por episodio",
                data=rows_to_csv_bytes(rows),
                file_name=f"entrenamiento_{algo_slug}_{trained['config_name']}.csv",
                mime="text/csv",
            )


def _resolve_sim_rl_agent(
    agent_option: str,
) -> tuple[QLearningAgent | SARSAAgent | None, dict[str, Any] | None, str]:
    """Resuelve y carga un agente RL desde JSON en disco o archivo subido sin entrenar."""
    available_models = _list_saved_models()
    source_mode = st.radio(
        "Origen de la tabla Q (JSON)",
        ("Archivo en outputs/models/", "Subir archivo JSON"),
        horizontal=True,
        key="sim_model_source",
    )

    if source_mode == "Archivo en outputs/models/":
        if not available_models:
            st.warning("No hay archivos JSON en `outputs/models/`.")
            return None, None, "none"

        preferred = "q_learning_best.json" if agent_option == "Q-Learning" else "sarsa_best.json"
        names = [p.name for p in available_models]
        default_idx = names.index(preferred) if preferred in names else 0
        chosen_name = st.selectbox(
            "Modelo JSON guardado",
            names,
            index=default_idx,
            key=f"sim_model_select_{agent_option}",
        )
        chosen_path = MODELS_DIR / chosen_name
        try:
            loaded_agent, info_dict = load_agent(chosen_path)
            return loaded_agent, info_dict, f"disk:{chosen_path.name}"
        except ValueError as exc:
            st.error(f"Error al cargar `{chosen_path}`: {exc}")
            return None, None, f"error:{chosen_path.name}"

    uploaded = st.file_uploader("Selecciona un archivo JSON de agente", type=["json"], key="sim_json_upload")
    if uploaded is None:
        st.info("Sube un archivo JSON válido para cargar la tabla Q.")
        return None, None, "upload:none"

    try:
        raw_bytes = uploaded.getvalue()
        loaded_agent, info_dict = _load_agent_from_uploaded_bytes(raw_bytes)
        return loaded_agent, info_dict, f"upload:{uploaded.name}:{len(raw_bytes)}"
    except ValueError as exc:
        st.error(f"Archivo JSON inválido: {exc}")
        return None, None, f"upload_err:{uploaded.name}"


def _render_simulation_tab() -> None:
    """Renderiza la pestaña de simulación interactiva paso a paso o completa."""
    st.subheader("Simulación interactiva (evaluación sin modificar la tabla Q)")

    col_agent, col_seed = st.columns(2)
    with col_agent:
        agent_option = st.selectbox("Agente", SIMULATION_AGENT_OPTIONS, key="sim_agent_option")
    with col_seed:
        climate_seed = int(st.number_input("Semilla climática", min_value=0, value=200_000, step=1, key="sim_climate_seed"))

    loaded_agent: BaseAgent | None = None
    loaded_info: dict[str, Any] | None = None
    model_sig = "baseline"

    if agent_option in ("Q-Learning", "SARSA"):
        loaded_agent, loaded_info, model_sig = _resolve_sim_rl_agent(agent_option)
        if loaded_agent is None:
            return
        expected_cls = QLearningAgent if agent_option == "Q-Learning" else SARSAAgent
        if not isinstance(loaded_agent, expected_cls):
            st.error(
                f"El archivo cargado corresponde a `{loaded_info['algorithm']}`, "
                f"pero seleccionaste `{agent_option}`."
            )
            return
        with st.expander("Detalles del modelo cargado"):
            st.json(loaded_info)

    session_signature = (agent_option, climate_seed, model_sig)
    if (
        "sim_state" not in st.session_state
        or st.session_state.get("sim_signature") != session_signature
    ):
        sim_agent = build_simulation_agent(agent_option, climate_seed, loaded_agent)
        st.session_state["sim_state"] = create_simulation_state(
            sim_agent,
            agent_option,
            climate_seed,
        )
        st.session_state["sim_signature"] = session_signature

    sim_state: dict[str, Any] = st.session_state["sim_state"]
    done = bool(sim_state["done"])

    btn1, btn2, btn3 = st.columns(3)
    with btn1:
        if st.button("Siguiente día", disabled=done, type="primary", width="stretch"):
            step_simulation(sim_state)
            st.rerun()
    with btn2:
        if st.button("Temporada completa", disabled=done, width="stretch"):
            run_full_simulation(sim_state)
            st.rerun()
    with btn3:
        if st.button("Reiniciar", width="stretch"):
            sim_agent = build_simulation_agent(agent_option, climate_seed, loaded_agent)
            st.session_state["sim_state"] = create_simulation_state(
                sim_agent,
                agent_option,
                climate_seed,
            )
            st.rerun()

    env: AgroMindEnv = sim_state["env"]
    last_step: dict[str, Any] | None = sim_state["last_step"]

    if last_step is not None:
        shown_day = int(last_step["day"])
        shown_weather_code = int(last_step["weather"])
    else:
        shown_day = env.t
        shown_weather_code = env.current_weather()

    weather_spec = WEATHER_TABLE[shown_weather_code]
    phase_code = get_phase(shown_day)

    if sim_state["done"]:
        if sim_state["survived"]:
            st.success(
                f"Temporada finalizada: el cultivo SOBREVIVIÓ los {MAX_DAYS} días "
                f"(eval_mode=True, tabla Q sin modificaciones)."
            )
        else:
            st.error(
                f"Temporada finalizada en el día {shown_day}: el cultivo MURIÓ (Salud = 0%, "
                f"penalización terminal B = {last_step['B']:.1f})."
            )
    else:
        st.info(
            f"Episodio en curso · Próximo día a ejecutar: {env.t} / {MAX_DAYS} "
            f"(eval_mode=True, sin exploración ni actualización de Q)."
        )

    left_col, right_col = st.columns([1.05, 1.45])
    with left_col:
        svg_html = render_crop_svg(
            growth=env.G,
            health=env.S,
            humidity=env.H,
            weather_code=shown_weather_code,
            done=sim_state["done"],
            survived=sim_state["survived"],
        )
        st.markdown(svg_html, unsafe_allow_html=True)

    with right_col:
        r1 = st.columns(3)
        r1[0].metric("Día", f"{shown_day} / {MAX_DAYS}" if sim_state["done"] else f"{env.t} / {MAX_DAYS}")
        r1[1].metric("Fase", f"{phase_code} · {PHASE_NAMES[phase_code]}")
        r1[2].metric(
            "Clima",
            f"{weather_spec.name} ({shown_weather_code})",
            delta=f"P={weather_spec.precipitation_mm}mm / E=-{weather_spec.evaporation_pts}",
            delta_color="off",
        )

        r2 = st.columns(3)
        r2[0].metric("Humedad (H)", f"{env.H} %")
        r2[1].metric("Salud (S)", f"{env.S} %")
        r2[2].metric("Crecimiento (G)", f"{env.G:.1f} / 180", delta=f"{100.0 * env.G / 180.0:.1f}%")

        r3 = st.columns(3)
        r3[0].metric("Agua acumulada (W)", f"{env.W} mm")
        if last_step is not None:
            action_code = int(last_step["action"])
            r3[1].metric("Última acción", f"{ACTION_NAMES[action_code]} ({last_step['irrigation_mm']} mm)")
            r3[2].metric(
                "Recompensa acumulada",
                f"{last_step['total_reward']:.1f}",
                delta=f"Paso: {last_step['R_paso']:+.1f} (Diaria {last_step['R_diaria']:+.1f}, Bono {last_step['B']:+.1f})",
                delta_color="off",
            )
        else:
            r3[1].metric("Última acción", "Sin ejecutar")
            r3[2].metric("Recompensa acumulada", "0.0")

    st.markdown("#### Trazabilidad diaria")
    trace_rows: list[dict[str, Any]] = sim_state["trace_rows"]
    if trace_rows:
        st.dataframe(pd.DataFrame(trace_rows), width="stretch", height=280)
        st.download_button(
            label="Descargar CSV de trazabilidad diaria",
            data=rows_to_csv_bytes(trace_rows),
            file_name=f"trazabilidad_{agent_option.lower().replace(' ', '_')}_seed_{climate_seed}.csv",
            mime="text/csv",
        )
    else:
        st.caption("Ejecute al menos un día para visualizar y descargar la trazabilidad.")


def _render_comparison_tab() -> None:
    """Renderiza la comparación de los 5 agentes en semillas 200,000 a 200,099."""
    st.subheader("Comparación oficial en prueba final (semillas 200,000–200,099)")
    st.caption(
        "Evalúa los cinco agentes exactamente sobre las mismas 100 secuencias climáticas "
        "con eval_mode=True, sin volver a entrenar ni ajustar parámetros."
    )

    available_models = _list_saved_models()
    model_names = [p.name for p in available_models]
    if not model_names:
        st.warning("No se encontraron modelos en `outputs/models/`. Entrena o genera modelos primero.")
        return

    col_q, col_s = st.columns(2)
    with col_q:
        q_default = model_names.index("q_learning_best.json") if "q_learning_best.json" in model_names else 0
        q_model_name = st.selectbox("Modelo Q-Learning", model_names, index=q_default, key="cmp_q_model")
    with col_s:
        s_default = model_names.index("sarsa_best.json") if "sarsa_best.json" in model_names else 0
        s_model_name = st.selectbox("Modelo SARSA", model_names, index=s_default, key="cmp_s_model")

    cmp_key = (q_model_name, s_model_name)
    recalc = st.button("Ejecutar / Actualizar comparación (100 temporadas)")

    if recalc or st.session_state.get("comparison_key") != cmp_key:
        try:
            q_agent, _ = load_agent(MODELS_DIR / q_model_name)
            sarsa_agent, _ = load_agent(MODELS_DIR / s_model_name)
            if not isinstance(q_agent, QLearningAgent):
                st.error(f"`{q_model_name}` no es un modelo Q-Learning.")
                return
            if not isinstance(sarsa_agent, SARSAAgent):
                st.error(f"`{s_model_name}` no es un modelo SARSA.")
                return

            with st.spinner("Evaluando los 5 agentes en semillas 200,000–200,099..."):
                summary_rows, per_season_rows, _ = evaluate_agents(
                    {
                        "Aleatorio": lambda s: RandomAgent(seed=s + RANDOM_EVAL_SEED_OFFSET),
                        "Riego fijo": lambda _s: FixedIrrigationAgent(),
                        "Riego por umbral": lambda _s: ThresholdAgent(),
                        "Q-Learning": lambda _s, a=q_agent: a,
                        "SARSA": lambda _s, a=sarsa_agent: a,
                    },
                    TEST_SEEDS,
                )
            st.session_state["comparison_results"] = {
                "summary_rows": summary_rows,
                "per_season_rows": per_season_rows,
            }
            st.session_state["comparison_key"] = cmp_key
        except ValueError as exc:
            st.error(f"No se pudieron cargar los modelos seleccionados: {exc}")
            return

    cmp_data = st.session_state.get("comparison_results")
    if not cmp_data:
        return

    summary_rows = cmp_data["summary_rows"]
    per_season_rows = cmp_data["per_season_rows"]

    st.markdown("#### Promedios por agente")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch")

    fig = _build_comparison_figure(summary_rows)
    st.pyplot(fig)
    plt.close(fig)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Descargar CSV de promedios",
            data=rows_to_csv_bytes(summary_rows),
            file_name="evaluacion_comparativa_resumen.csv",
            mime="text/csv",
        )
    with dl2:
        st.download_button(
            label="Descargar CSV por temporada",
            data=rows_to_csv_bytes(per_season_rows),
            file_name="evaluacion_comparativa_temporadas.csv",
            mime="text/csv",
        )

    st.markdown("#### Resultados por temporada")
    df_seasons = pd.DataFrame(per_season_rows)
    agent_filter = st.selectbox(
        "Filtrar por agente",
        ("Todos",) + SIMULATION_AGENT_OPTIONS,
        key="cmp_season_filter",
    )
    if agent_filter != "Todos":
        df_seasons = df_seasons[df_seasons["agent"] == agent_filter]
    st.dataframe(df_seasons, width="stretch", height=300)


def main() -> None:
    """Punto de entrada principal de la aplicación Streamlit AgroMind."""
    st.set_page_config(page_title="AgroMind — Riego Inteligente RL", page_icon="🥔", layout="wide")
    st.title("AgroMind — Simulador de Riego de Papa con RL Tabular")
    st.caption("Entrenamiento, simulación y evaluación reproducible con Q-Learning, SARSA y Baselines")

    tab_train, tab_sim, tab_cmp = st.tabs(["Entrenamiento", "Simulación", "Comparación"])
    with tab_train:
        _render_training_tab()
    with tab_sim:
        _render_simulation_tab()
    with tab_cmp:
        _render_comparison_tab()


if __name__ == "__main__":
    main()
