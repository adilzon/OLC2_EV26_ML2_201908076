"""Agentes de referencia (baselines) y agentes RL tabulares (Q-Learning y SARSA)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import product
import random
from typing import Final

import numpy as np

from src.env import State, VALID_ACTIONS


NUM_PHASES: Final[int] = 3
NUM_HUMIDITY_LEVELS: Final[int] = 5
NUM_WEATHER_CODES: Final[int] = 4
NUM_HEALTH_LEVELS: Final[int] = 4
NUM_ACTIONS: Final[int] = len(VALID_ACTIONS)

ALL_STATES: Final[tuple[State, ...]] = tuple(
    product(
        range(NUM_PHASES),
        range(NUM_HUMIDITY_LEVELS),
        range(NUM_WEATHER_CODES),
        range(NUM_HEALTH_LEVELS),
    )
)

THRESHOLD_HUMIDITY: Final[int] = 45


def _is_valid_int(value: object) -> bool:
    """Verifica que un valor sea int real (excluyendo bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_action(action: int) -> None:
    """Valida que la acción pertenezca a {0, 1, 2, 3}."""
    if not _is_valid_int(action) or action not in VALID_ACTIONS:
        raise ValueError(f"Acción inválida: {action!r}. Debe pertenecer a {VALID_ACTIONS}.")


def _validate_state(state: object) -> State:
    """Valida que el estado discreto sea una tupla válida (F, H_nivel, C, S_nivel)."""
    if (
        not isinstance(state, tuple)
        or len(state) != 4
        or not all(_is_valid_int(v) for v in state)
    ):
        raise ValueError(f"Estado inválido: {state!r}. Debe ser una tupla de 4 enteros.")
    f, h_lvl, c, s_lvl = state
    if not (
        0 <= f < NUM_PHASES
        and 0 <= h_lvl < NUM_HUMIDITY_LEVELS
        and 0 <= c < NUM_WEATHER_CODES
        and 0 <= s_lvl < NUM_HEALTH_LEVELS
    ):
        raise ValueError(f"Estado fuera de rango: {state!r}.")
    return state


class BaseAgent(ABC):
    """Interfaz común para los cinco agentes de AgroMind."""

    name: str = "BaseAgent"

    @abstractmethod
    def select_action(
        self,
        state: State | None,
        H: int | None = None,
        eval_mode: bool = False,
    ) -> int:
        """Selecciona una acción válida en {0, 1, 2, 3}."""


class RandomAgent(BaseAgent):
    """Baseline aleatorio uniforme con generador independiente."""

    name: str = "Aleatorio"

    def __init__(self, seed: int | None = None) -> None:
        if seed is not None and not _is_valid_int(seed):
            raise ValueError(f"La semilla debe ser un entero o None, recibido: {seed!r}.")
        self.seed = seed
        self.rng = random.Random(seed)

    def select_action(
        self,
        state: State | None,
        H: int | None = None,
        eval_mode: bool = False,
    ) -> int:
        return self.rng.choice(VALID_ACTIONS)


class FixedIrrigationAgent(BaseAgent):
    """Baseline de riego fijo: aplica siempre 5 mm (acción 1)."""

    name: str = "Riego fijo"

    def select_action(
        self,
        state: State | None,
        H: int | None = None,
        eval_mode: bool = False,
    ) -> int:
        return 1


class ThresholdAgent(BaseAgent):
    """Baseline por umbral: aplica 10 mm (acción 2) si la humedad exacta H < 45."""

    name: str = "Riego por umbral"

    def select_action(
        self,
        state: State | None,
        H: int | None = None,
        eval_mode: bool = False,
    ) -> int:
        if H is None:
            raise ValueError("ThresholdAgent requiere el valor exacto de humedad H.")
        if not _is_valid_int(H) or not (0 <= H <= 100):
            raise ValueError(f"H debe ser un entero en [0, 100], recibido: {H!r}.")
        return 2 if H < THRESHOLD_HUMIDITY else 0


class TabularRLAgent(BaseAgent):
    """Base común para agentes tabulares de Aprendizaje por Refuerzo (240x4)."""

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int | None = None,
    ) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha debe estar en [0, 1], recibido: {alpha!r}.")
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"gamma debe estar en [0, 1], recibido: {gamma!r}.")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon debe estar en [0, 1], recibido: {epsilon!r}.")
        if not (0.0 <= epsilon_min <= 1.0):
            raise ValueError(f"epsilon_min debe estar en [0, 1], recibido: {epsilon_min!r}.")
        if not (0.0 <= epsilon_decay <= 1.0):
            raise ValueError(f"epsilon_decay debe estar en [0, 1], recibido: {epsilon_decay!r}.")
        if seed is not None and not _is_valid_int(seed):
            raise ValueError(f"seed debe ser un entero o None, recibido: {seed!r}.")

        self.alpha: float = float(alpha)
        self.gamma: float = float(gamma)
        self.epsilon: float = float(epsilon)
        self.epsilon_min: float = float(epsilon_min)
        self.epsilon_decay: float = float(epsilon_decay)
        self.seed: int | None = seed
        self.rng: random.Random = random.Random(seed)
        self.q_table: dict[State, list[float]] = {
            state: [0.0] * NUM_ACTIONS for state in ALL_STATES
        }

    def get_q_values(self, state: State) -> list[float]:
        """Retorna una copia de los 4 valores Q para el estado dado."""
        valid_state = _validate_state(state)
        return list(self.q_table[valid_state])

    def set_q_value(self, state: State, action: int, value: float) -> None:
        """Asigna manualmente un valor Q(s, a)."""
        valid_state = _validate_state(state)
        _validate_action(action)
        self.q_table[valid_state][action] = float(value)

    def decay_epsilon(self) -> float:
        """Aplica decaimiento multiplicativo respetando epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def select_action(
        self,
        state: State | None,
        H: int | None = None,
        eval_mode: bool = False,
    ) -> int:
        valid_state = _validate_state(state)
        q_values = self.q_table[valid_state]

        if eval_mode:
            max_q = max(q_values)
            for action, q_val in enumerate(q_values):
                if q_val == max_q:
                    return action

        if self.rng.random() < self.epsilon:
            return self.rng.choice(VALID_ACTIONS)

        max_q = max(q_values)
        best_actions = [action for action, q_val in enumerate(q_values) if q_val == max_q]
        if len(best_actions) == 1:
            return best_actions[0]
        return self.rng.choice(best_actions)

    def _apply_td_update(self, state: State, action: int, target: float) -> float:
        """Aplica la actualización de diferencia temporal y retorna el nuevo Q(s, a)."""
        valid_state = _validate_state(state)
        _validate_action(action)
        current_q = self.q_table[valid_state][action]
        new_q = current_q + self.alpha * (target - current_q)
        self.q_table[valid_state][action] = new_q
        return new_q

    def to_numpy(self) -> np.ndarray:
        """Convierte la tabla Q a un arreglo NumPy de forma (3, 5, 4, 4, 4)."""
        arr = np.zeros(
            (NUM_PHASES, NUM_HUMIDITY_LEVELS, NUM_WEATHER_CODES, NUM_HEALTH_LEVELS, NUM_ACTIONS),
            dtype=np.float64,
        )
        for state, values in self.q_table.items():
            arr[state] = values
        return arr

    def load_numpy(self, arr: np.ndarray) -> None:
        """Carga la tabla Q desde un arreglo NumPy de forma (3, 5, 4, 4, 4)."""
        expected_shape = (
            NUM_PHASES,
            NUM_HUMIDITY_LEVELS,
            NUM_WEATHER_CODES,
            NUM_HEALTH_LEVELS,
            NUM_ACTIONS,
        )
        if arr.shape != expected_shape:
            raise ValueError(
                f"Forma inválida para tabla Q: {arr.shape}, esperada: {expected_shape}."
            )
        for state in ALL_STATES:
            self.q_table[state] = [float(v) for v in arr[state]]


class QLearningAgent(TabularRLAgent):
    """Agente Q-Learning tabular (off-policy)."""

    name: str = "Q-Learning"

    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State | None,
        done: bool,
    ) -> float:
        """Actualiza Q(s, a) usando max_a' Q(s', a') si el paso no es terminal."""
        if done:
            target = float(reward)
        else:
            if next_state is None:
                raise ValueError("next_state no puede ser None cuando done=False.")
            valid_next = _validate_state(next_state)
            target = float(reward) + self.gamma * max(self.q_table[valid_next])
        return self._apply_td_update(state, action, target)


class SARSAAgent(TabularRLAgent):
    """Agente SARSA tabular (on-policy)."""

    name: str = "SARSA"

    def update(
        self,
        state: State,
        action: int,
        reward: float,
        next_state: State | None,
        next_action: int | None,
        done: bool,
    ) -> float:
        """Actualiza Q(s, a) usando Q(s', a') de la acción seleccionada por la política."""
        if done:
            target = float(reward)
        else:
            if next_state is None or next_action is None:
                raise ValueError("next_state y next_action no pueden ser None cuando done=False.")
            valid_next = _validate_state(next_state)
            _validate_action(next_action)
            target = float(reward) + self.gamma * self.q_table[valid_next][next_action]
        return self._apply_td_update(state, action, target)
