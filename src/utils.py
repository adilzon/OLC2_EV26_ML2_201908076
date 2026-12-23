"""Utilidades de persistencia JSON de agentes RL y exportación CSV para AgroMind."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.agents import (
    NUM_ACTIONS,
    NUM_HEALTH_LEVELS,
    NUM_HUMIDITY_LEVELS,
    NUM_PHASES,
    NUM_WEATHER_CODES,
    QLearningAgent,
    SARSAAgent,
)


Q_TABLE_SHAPE: Final[tuple[int, int, int, int, int]] = (
    NUM_PHASES,
    NUM_HUMIDITY_LEVELS,
    NUM_WEATHER_CODES,
    NUM_HEALTH_LEVELS,
    NUM_ACTIONS,
)

STATE_SCHEMA: Final[dict[str, Any]] = {
    "shape": list(Q_TABLE_SHAPE),
    "num_states": NUM_PHASES * NUM_HUMIDITY_LEVELS * NUM_WEATHER_CODES * NUM_HEALTH_LEVELS,
    "num_actions": NUM_ACTIONS,
    "total_q_values": (
        NUM_PHASES * NUM_HUMIDITY_LEVELS * NUM_WEATHER_CODES * NUM_HEALTH_LEVELS * NUM_ACTIONS
    ),
    "components": {
        "phase": {
            "index": 0,
            "size": NUM_PHASES,
            "labels": {
                "0": "Temprana (días 1-30)",
                "1": "Media (días 31-60)",
                "2": "Tardía (días 61-90)",
            },
        },
        "humidity_level": {
            "index": 1,
            "size": NUM_HUMIDITY_LEVELS,
            "labels": {
                "0": "Muy baja (0-29)",
                "1": "Baja (30-44)",
                "2": "Adecuada (45-75)",
                "3": "Alta (76-85)",
                "4": "Muy alta (86-100)",
            },
        },
        "weather": {
            "index": 2,
            "size": NUM_WEATHER_CODES,
            "labels": {
                "0": "Soleado",
                "1": "Nublado",
                "2": "Lluvia ligera",
                "3": "Lluvia fuerte",
            },
        },
        "health_level": {
            "index": 3,
            "size": NUM_HEALTH_LEVELS,
            "labels": {
                "0": "Crítica (1-24)",
                "1": "Baja (25-49)",
                "2": "Media (50-69)",
                "3": "Alta (70-100)",
            },
            "terminal_note": "S == 0 es estado terminal",
        },
        "actions": {
            "index": 4,
            "size": NUM_ACTIONS,
            "labels": {
                "0": "No regar (0 mm)",
                "1": "Riego bajo (5 mm)",
                "2": "Riego medio (10 mm)",
                "3": "Riego alto (15 mm)",
            },
        },
    },
}

_REQUIRED_TOP_KEYS: Final[frozenset[str]] = frozenset(
    {"algorithm", "hyperparameters", "state_schema", "metadata", "q_table"}
)
_REQUIRED_HP_KEYS: Final[frozenset[str]] = frozenset(
    {"alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay", "seed"}
)
_ALGORITHM_MAP: Final[dict[str, type[QLearningAgent] | type[SARSAAgent]]] = {
    "q_learning": QLearningAgent,
    "sarsa": SARSAAgent,
}


def _is_real_number(value: object) -> bool:
    """Verifica que un valor sea numérico (int o float, excluyendo bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_and_convert_q_table(raw_q_table: object) -> np.ndarray:
    """Valida recursivamente forma (3, 5, 4, 4, 4), tipo numérico y finitud de q_table."""
    expected_dims = Q_TABLE_SHAPE

    def _check_level(node: object, depth: int) -> None:
        if depth == len(expected_dims):
            if not _is_real_number(node) or not math.isfinite(float(node)):
                raise ValueError(
                    f"Valor Q inválido o no finito en q_table: {node!r}."
                )
            return

        if not isinstance(node, list) or len(node) != expected_dims[depth]:
            actual_len = len(node) if isinstance(node, list) else type(node).__name__
            raise ValueError(
                f"Dimensión inválida en profundidad {depth} de q_table: "
                f"esperada {expected_dims[depth]}, recibida {actual_len}."
            )
        for child in node:
            _check_level(child, depth + 1)

    _check_level(raw_q_table, 0)
    q_array = np.asarray(raw_q_table, dtype=np.float64)
    if q_array.shape != Q_TABLE_SHAPE or not np.isfinite(q_array).all():
        raise ValueError("La tabla Q no cumple la forma esperada o contiene valores no finitos.")
    return q_array


def save_agent(
    agent: QLearningAgent | SARSAAgent,
    filepath: str | Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Guarda un agente RL tabular (Q-Learning o SARSA) en un único archivo JSON."""
    if isinstance(agent, QLearningAgent):
        algorithm = "q_learning"
    elif isinstance(agent, SARSAAgent):
        algorithm = "sarsa"
    else:
        raise ValueError(
            "Solo se pueden guardar instancias de QLearningAgent o SARSAAgent."
        )

    if metadata is None:
        metadata_payload: dict[str, Any] = {}
    elif isinstance(metadata, dict):
        metadata_payload = dict(metadata)
    else:
        raise ValueError("metadata debe ser un diccionario o None.")

    q_array = agent.to_numpy()
    if not np.isfinite(q_array).all():
        raise ValueError("La tabla Q contiene valores NaN o infinitos y no puede serializarse.")

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "algorithm": algorithm,
        "hyperparameters": {
            "alpha": agent.alpha,
            "gamma": agent.gamma,
            "epsilon": agent.epsilon,
            "epsilon_min": agent.epsilon_min,
            "epsilon_decay": agent.epsilon_decay,
            "seed": agent.seed,
        },
        "state_schema": STATE_SCHEMA,
        "metadata": metadata_payload,
        "q_table": q_array.tolist(),
    }

    try:
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Error al serializar el agente a JSON: {exc}") from exc

    return path


def load_agent(
    filepath: str | Path,
) -> tuple[QLearningAgent | SARSAAgent, dict[str, Any]]:
    """Carga y valida un agente RL tabular desde un archivo JSON."""
    path = Path(filepath)
    if not path.is_file():
        raise ValueError(f"No existe el archivo del modelo: {path}")

    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"No se pudo leer un JSON válido en {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("El archivo JSON del agente debe contener un objeto raíz.")

    missing_top = _REQUIRED_TOP_KEYS - set(data.keys())
    if missing_top:
        raise ValueError(f"Faltan claves obligatorias en el JSON: {sorted(missing_top)}.")

    algorithm = data["algorithm"]
    if not isinstance(algorithm, str) or algorithm not in _ALGORITHM_MAP:
        raise ValueError(
            f"Algoritmo inválido: {algorithm!r}. Debe ser 'q_learning' o 'sarsa'."
        )

    hp = data["hyperparameters"]
    if not isinstance(hp, dict):
        raise ValueError("El campo 'hyperparameters' debe ser un diccionario.")
    missing_hp = _REQUIRED_HP_KEYS - set(hp.keys())
    if missing_hp:
        raise ValueError(f"Faltan hiperparámetros obligatorios: {sorted(missing_hp)}.")

    for hp_name in ("alpha", "gamma", "epsilon", "epsilon_min", "epsilon_decay"):
        if not _is_real_number(hp[hp_name]) or not math.isfinite(float(hp[hp_name])):
            raise ValueError(f"Hiperparámetro inválido '{hp_name}': {hp[hp_name]!r}.")

    seed = hp["seed"]
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError(f"El hiperparámetro 'seed' debe ser int o None, recibido: {seed!r}.")

    if data["state_schema"] != STATE_SCHEMA:
        raise ValueError("El campo 'state_schema' no coincide con STATE_SCHEMA.")

    if not isinstance(data["metadata"], dict):
        raise ValueError("El campo 'metadata' debe ser un diccionario.")

    q_array = _validate_and_convert_q_table(data["q_table"])

    agent_cls = _ALGORITHM_MAP[algorithm]
    agent = agent_cls(
        alpha=float(hp["alpha"]),
        gamma=float(hp["gamma"]),
        epsilon=float(hp["epsilon"]),
        epsilon_min=float(hp["epsilon_min"]),
        epsilon_decay=float(hp["epsilon_decay"]),
        seed=seed,
    )
    agent.load_numpy(q_array)

    info_dict: dict[str, Any] = {
        "algorithm": algorithm,
        "hyperparameters": {
            "alpha": float(hp["alpha"]),
            "gamma": float(hp["gamma"]),
            "epsilon": float(hp["epsilon"]),
            "epsilon_min": float(hp["epsilon_min"]),
            "epsilon_decay": float(hp["epsilon_decay"]),
            "seed": seed,
        },
        "state_schema": dict(data["state_schema"]),
        "metadata": dict(data["metadata"]),
    }
    return agent, info_dict


def export_rows_to_csv(
    rows: list[dict[str, Any]],
    filepath: str | Path,
    fieldnames: list[str] | None = None,
) -> Path:
    """Exporta una lista de diccionarios homogéneos a CSV validando columnas exactas."""
    if not isinstance(rows, list):
        raise ValueError("rows debe ser una lista de diccionarios.")

    if not rows and fieldnames is None:
        raise ValueError("Debe proporcionar al menos una fila o especificar fieldnames.")

    if fieldnames is None:
        if not isinstance(rows[0], dict):
            raise ValueError("Cada fila debe ser un diccionario.")
        resolved_fieldnames = list(rows[0].keys())
    else:
        resolved_fieldnames = list(fieldnames)

    if not resolved_fieldnames or len(set(resolved_fieldnames)) != len(resolved_fieldnames):
        raise ValueError("fieldnames no puede estar vacío ni contener columnas duplicadas.")

    expected_keys = set(resolved_fieldnames)
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"La fila en índice {idx} no es un diccionario.")
        row_keys = set(row.keys())
        if row_keys != expected_keys:
            missing = sorted(expected_keys - row_keys)
            extra = sorted(row_keys - expected_keys)
            raise ValueError(
                f"Columnas inconsistentes en la fila {idx}: faltantes={missing}, sobrantes={extra}."
            )

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=resolved_fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return path
