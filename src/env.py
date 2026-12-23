"""Entorno de simulación agrícola AgroMind para Aprendizaje por Refuerzo tabular."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Final


MAX_DAYS: Final[int] = 90

INITIAL_DAY: Final[int] = 1
INITIAL_HUMIDITY: Final[int] = 50
INITIAL_HEALTH: Final[int] = 80
INITIAL_GROWTH: Final[float] = 0.0
INITIAL_WATER: Final[int] = 0
INITIAL_TOTAL_REWARD: Final[float] = 0.0
INITIAL_OPTIMAL_DAYS: Final[int] = 0

OPTIMAL_HUMIDITY_MIN: Final[int] = 45
OPTIMAL_HUMIDITY_MAX: Final[int] = 75

VALID_ACTIONS: Final[tuple[int, ...]] = (0, 1, 2, 3)
IRRIGATION_STEP_MM: Final[int] = 5

ACTION_NAMES: Final[dict[int, str]] = {
    0: "No regar",
    1: "Riego bajo",
    2: "Riego medio",
    3: "Riego alto",
}

WEATHER_CODES: Final[list[int]] = [0, 1, 2, 3]
WEATHER_WEIGHTS: Final[list[int]] = [45, 30, 15, 10]


@dataclass(frozen=True, slots=True)
class WeatherSpec:
    """Especificación climática diaria del entorno AgroMind."""

    code: int
    name: str
    weight: int
    precipitation_mm: int
    evaporation_pts: int


WEATHER_TABLE: Final[dict[int, WeatherSpec]] = {
    0: WeatherSpec(code=0, name="Soleado", weight=45, precipitation_mm=0, evaporation_pts=8),
    1: WeatherSpec(code=1, name="Nublado", weight=30, precipitation_mm=0, evaporation_pts=5),
    2: WeatherSpec(code=2, name="Lluvia ligera", weight=15, precipitation_mm=5, evaporation_pts=3),
    3: WeatherSpec(code=3, name="Lluvia fuerte", weight=10, precipitation_mm=10, evaporation_pts=2),
}

State = tuple[int, int, int, int]


def clip(x: int | float, low: int | float = 0, high: int | float = 100) -> int | float:
    """Limita un valor al intervalo cerrado [low, high]."""
    if x < low:
        return low
    if x > high:
        return high
    return x


def _is_valid_int(value: object) -> bool:
    """Verifica que un valor sea int real (excluyendo bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def get_irrigation_mm(action: int) -> int:
    """Retorna la lámina de riego I(a) = 5 * a en milímetros."""
    if not _is_valid_int(action) or action not in VALID_ACTIONS:
        raise ValueError(f"Acción inválida: {action!r}. Debe pertenecer a {VALID_ACTIONS}.")
    return IRRIGATION_STEP_MM * action


def generate_weather_sequence(seed: int, k: int = MAX_DAYS) -> list[int]:
    """Genera una secuencia reproducible de k códigos climáticos."""
    if not _is_valid_int(seed):
        raise ValueError(f"La semilla debe ser un entero, recibido: {seed!r}.")
    if not _is_valid_int(k) or k < 1:
        raise ValueError(f"La longitud k debe ser un entero >= 1, recibido: {k!r}.")
    return random.Random(seed).choices(WEATHER_CODES, weights=WEATHER_WEIGHTS, k=k)


def get_phase(day: int) -> int:
    """Discretiza el día (1..90) en fase fenológica: 0 (1-30), 1 (31-60), 2 (61-90)."""
    if not _is_valid_int(day) or not (1 <= day <= MAX_DAYS):
        raise ValueError(f"El día debe estar en [1, {MAX_DAYS}], recibido: {day!r}.")
    if day <= 30:
        return 0
    if day <= 60:
        return 1
    return 2


def get_humidity_level(h: int) -> int:
    """Discretiza la humedad H en [0, 100] a niveles 0..4."""
    if not _is_valid_int(h) or not (0 <= h <= 100):
        raise ValueError(f"La humedad debe ser un entero en [0, 100], recibido: {h!r}.")
    if h <= 29:
        return 0
    if h <= 44:
        return 1
    if h <= 75:
        return 2
    if h <= 85:
        return 3
    return 4


def get_health_level(s: int) -> int:
    """Discretiza la salud S en [1, 100] a niveles 0..3 (S == 0 es terminal)."""
    if not _is_valid_int(s) or not (1 <= s <= 100):
        raise ValueError(
            f"La salud no terminal debe ser un entero en [1, 100], recibido: {s!r}."
        )
    if s <= 24:
        return 0
    if s <= 49:
        return 1
    if s <= 69:
        return 2
    return 3


def discretize_state(day: int, h: int, weather: int, s: int) -> State:
    """Construye la tupla discreta de estado (F, H_nivel, C, S_nivel)."""
    if not _is_valid_int(weather) or weather not in WEATHER_TABLE:
        raise ValueError(f"Código de clima inválido: {weather!r}. Debe estar en {{0, 1, 2, 3}}.")
    return (
        get_phase(day),
        get_humidity_level(h),
        weather,
        get_health_level(s),
    )


def _humidity_effects(h_new: int) -> tuple[int, int]:
    """Devuelve (delta_S, R_H) según la banda de humedad resultante."""
    if 45 <= h_new <= 75:
        return 3, 5
    if (30 <= h_new <= 44) or (76 <= h_new <= 85):
        return 1, 2
    if (20 <= h_new <= 29) or (86 <= h_new <= 95):
        return -3, -3
    return -6, -8


def _compute_growth_delta(h_new: int, s_new: int) -> float:
    """Calcula el incremento diario de crecimiento en orden estricto de prioridad."""
    if s_new == 0:
        return 0.0
    if (OPTIMAL_HUMIDITY_MIN <= h_new <= OPTIMAL_HUMIDITY_MAX) and (s_new >= 70):
        return 2.0
    if (30 <= h_new <= 85) and (s_new >= 40):
        return 1.0
    return 0.2


def _compute_health_reward(s_prev: int, s_new: int) -> int:
    """Calcula R_S comparando la salud posterior al clip contra la salud previa."""
    if s_new > s_prev:
        return 2
    if s_new == s_prev:
        return 0
    return -2


class AgroMindEnv:
    """Entorno de simulación diaria de riego de papa con dinámica determinista dado el clima."""

    def __init__(self) -> None:
        self.t: int = INITIAL_DAY
        self.H: int = INITIAL_HUMIDITY
        self.S: int = INITIAL_HEALTH
        self.G: float = INITIAL_GROWTH
        self.W: int = INITIAL_WATER
        self.total_reward: float = INITIAL_TOTAL_REWARD
        self.optimal_days: int = INITIAL_OPTIMAL_DAYS
        self.done: bool = True
        self.survived: bool = False
        self.weather_sequence: list[int] = []
        self._initialized: bool = False

    def reset(
        self,
        seed: int | None = None,
        weather_sequence: list[int] | None = None,
    ) -> State:
        """Reinicia la temporada y retorna el estado discreto inicial del día 1."""
        if seed is None and weather_sequence is None:
            raise ValueError(
                "Debe proporcionar seed o weather_sequence para garantizar reproducibilidad."
            )

        if weather_sequence is not None:
            if len(weather_sequence) != MAX_DAYS or not all(
                _is_valid_int(code) and code in WEATHER_TABLE for code in weather_sequence
            ):
                raise ValueError(
                    f"weather_sequence debe contener exactamente {MAX_DAYS} códigos en {{0, 1, 2, 3}}."
                )
            self.weather_sequence = list(weather_sequence)
        else:
            assert seed is not None
            self.weather_sequence = generate_weather_sequence(seed, MAX_DAYS)

        self.t = INITIAL_DAY
        self.H = INITIAL_HUMIDITY
        self.S = INITIAL_HEALTH
        self.G = INITIAL_GROWTH
        self.W = INITIAL_WATER
        self.total_reward = INITIAL_TOTAL_REWARD
        self.optimal_days = INITIAL_OPTIMAL_DAYS
        self.done = False
        self.survived = False
        self._initialized = True

        return self.current_state()

    def current_weather(self) -> int:
        """Retorna el código climático del día actual."""
        if not self._initialized or self.done:
            raise RuntimeError("No hay un episodio activo para consultar el clima actual.")
        return self.weather_sequence[self.t - 1]

    def current_state(self) -> State:
        """Retorna el estado discreto del día actual antes de ejecutar una acción."""
        if not self._initialized or self.done:
            raise RuntimeError("No hay un episodio activo para observar el estado actual.")
        return discretize_state(self.t, self.H, self.weather_sequence[self.t - 1], self.S)

    def step(self, action: int) -> tuple[State | None, float, bool, dict[str, object]]:
        """Ejecuta un día simulado con la acción indicada y retorna (next_state, R_paso, done, info)."""
        if not self._initialized:
            raise RuntimeError("Debe llamar a reset() antes de ejecutar step().")
        if self.done:
            raise RuntimeError("El episodio ya finalizó; llame a reset() para iniciar otro.")
        if not _is_valid_int(action) or action not in VALID_ACTIONS:
            raise ValueError(f"Acción inválida: {action!r}. Debe pertenecer a {VALID_ACTIONS}.")

        observed_state = self.current_state()
        executed_day = self.t
        weather = self.weather_sequence[executed_day - 1]
        weather_spec = WEATHER_TABLE[weather]
        irrigation_mm = get_irrigation_mm(action)

        # a) Actualización de humedad
        h_new = int(
            clip(
                self.H + (irrigation_mm + weather_spec.precipitation_mm) - weather_spec.evaporation_pts,
                0,
                100,
            )
        )

        # b) Actualización de salud
        delta_s, r_h = _humidity_effects(h_new)
        s_new = int(clip(self.S + delta_s, 0, 100))

        # c) Actualización de crecimiento
        delta_g = _compute_growth_delta(h_new, s_new)
        g_new = round(self.G + delta_g, 10)

        # d) Consumo acumulado de agua de riego (excluye precipitación)
        w_new = self.W + irrigation_mm

        # e) Días en banda óptima de humedad resultante
        if OPTIMAL_HUMIDITY_MIN <= h_new <= OPTIMAL_HUMIDITY_MAX:
            self.optimal_days += 1

        # f) Recompensa diaria
        r_s = _compute_health_reward(self.S, s_new)
        r_diaria = float(r_h + r_s) - (irrigation_mm / 5.0)

        # g) Condición terminal y bono B (aplicado una sola vez)
        if s_new == 0:
            done = True
            bonus = -30.0
            survived = False
        elif executed_day == MAX_DAYS:
            done = True
            bonus = round(20.0 + 0.5 * g_new, 10)
            survived = True
        else:
            done = False
            bonus = 0.0
            survived = False

        r_paso = round(r_diaria + bonus, 10)

        # h) Actualizar estado interno del entorno
        self.H = h_new
        self.S = s_new
        self.G = g_new
        self.W = w_new
        self.total_reward = round(self.total_reward + r_paso, 10)
        self.done = done
        self.survived = survived

        # i) Avanzar reloj y observar siguiente estado si el episodio continúa
        if done:
            next_state: State | None = None
        else:
            self.t += 1
            next_state = discretize_state(self.t, self.H, self.weather_sequence[self.t - 1], self.S)

        # j) Construir diccionario de trazabilidad
        info: dict[str, object] = {
            "day": executed_day,
            "state": observed_state,
            "weather": weather,
            "action": action,
            "irrigation_mm": irrigation_mm,
            "H": self.H,
            "S": self.S,
            "G": self.G,
            "delta_G": delta_g,
            "W": self.W,
            "R_diaria": r_diaria,
            "B": bonus,
            "R_paso": r_paso,
            "total_reward": self.total_reward,
            "optimal_days": self.optimal_days,
            "done": self.done,
            "survived": self.survived,
        }
        return next_state, r_paso, done, info
