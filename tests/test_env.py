"""Pruebas unitarias para el entorno de simulación AgroMindEnv."""

import unittest

from src.env import (
    MAX_DAYS,
    WEATHER_TABLE,
    AgroMindEnv,
    clip,
    discretize_state,
    generate_weather_sequence,
    get_health_level,
    get_humidity_level,
    get_phase,
)


class TestAgroMindEnv(unittest.TestCase):
    """Suite de validación de reglas, discretización, reproducibilidad y trazabilidad."""

    def test_three_day_reference_sequence(self) -> None:
        env = AgroMindEnv()
        weather_seq = [0, 1, 2] + [0] * 87
        initial_state = env.reset(weather_sequence=weather_seq)
        self.assertEqual(initial_state, (0, 2, 0, 3))

        actions = [0, 2, 0]
        h_history: list[int] = []
        s_history: list[int] = []
        g_history: list[float] = []
        w_history: list[int] = []
        r_step_history: list[float] = []
        total_reward_history: list[float] = []

        expected_states = [(0, 2, 0, 3), (0, 1, 1, 3), (0, 2, 2, 3)]
        expected_next_states = [(0, 1, 1, 3), (0, 2, 2, 3), (0, 2, 0, 3)]

        for idx, action in enumerate(actions):
            next_state, reward, done, info = env.step(action)
            self.assertEqual(info["day"], idx + 1)
            self.assertEqual(info["state"], expected_states[idx])
            self.assertEqual(next_state, expected_next_states[idx])
            self.assertFalse(done)
            self.assertFalse(info["done"])
            self.assertFalse(info["survived"])
            self.assertEqual(info["B"], 0.0)

            h_history.append(int(info["H"]))
            s_history.append(int(info["S"]))
            g_history.append(float(info["G"]))
            w_history.append(int(info["W"]))
            r_step_history.append(reward)
            total_reward_history.append(float(info["total_reward"]))

        self.assertEqual(h_history, [42, 47, 49])
        self.assertEqual(s_history, [81, 84, 87])
        self.assertEqual(g_history, [1.0, 3.0, 5.0])
        self.assertEqual(w_history, [0, 10, 10])
        self.assertEqual(r_step_history, [4.0, 5.0, 7.0])
        self.assertEqual(total_reward_history, [4.0, 9.0, 16.0])
        self.assertEqual(env.optimal_days, 2)

    def test_clip_boundaries(self) -> None:
        self.assertEqual(clip(-10), 0)
        self.assertEqual(clip(0), 0)
        self.assertEqual(clip(55), 55)
        self.assertEqual(clip(100), 100)
        self.assertEqual(clip(120), 100)

    def test_weather_generation_reproducibility_and_validation(self) -> None:
        seq_a = generate_weather_sequence(100_000)
        seq_b = generate_weather_sequence(100_000)
        self.assertEqual(seq_a, seq_b)
        self.assertEqual(len(seq_a), MAX_DAYS)
        self.assertTrue(all(code in WEATHER_TABLE for code in seq_a))

        env = AgroMindEnv()
        with self.assertRaises(ValueError):
            env.reset()
        with self.assertRaises(ValueError):
            env.reset(weather_sequence=[0] * 89)
        with self.assertRaises(ValueError):
            env.reset(weather_sequence=[0] * 89 + [4])
        with self.assertRaises(ValueError):
            env.reset(weather_sequence=[True] + [0] * 89)  # type: ignore[list-item]

        external_seq = [0] * MAX_DAYS
        env.reset(weather_sequence=external_seq)
        external_seq[0] = 3
        self.assertEqual(env.weather_sequence[0], 0)

    def test_discretization_bins_and_state_space(self) -> None:
        self.assertEqual(get_phase(1), 0)
        self.assertEqual(get_phase(30), 0)
        self.assertEqual(get_phase(31), 1)
        self.assertEqual(get_phase(60), 1)
        self.assertEqual(get_phase(61), 2)
        self.assertEqual(get_phase(90), 2)

        self.assertEqual(get_humidity_level(0), 0)
        self.assertEqual(get_humidity_level(29), 0)
        self.assertEqual(get_humidity_level(30), 1)
        self.assertEqual(get_humidity_level(44), 1)
        self.assertEqual(get_humidity_level(45), 2)
        self.assertEqual(get_humidity_level(75), 2)
        self.assertEqual(get_humidity_level(76), 3)
        self.assertEqual(get_humidity_level(85), 3)
        self.assertEqual(get_humidity_level(86), 4)
        self.assertEqual(get_humidity_level(100), 4)

        self.assertEqual(get_health_level(1), 0)
        self.assertEqual(get_health_level(24), 0)
        self.assertEqual(get_health_level(25), 1)
        self.assertEqual(get_health_level(49), 1)
        self.assertEqual(get_health_level(50), 2)
        self.assertEqual(get_health_level(69), 2)
        self.assertEqual(get_health_level(70), 3)
        self.assertEqual(get_health_level(100), 3)

        with self.assertRaises(ValueError):
            get_health_level(0)

        self.assertEqual(discretize_state(1, 50, 0, 80), (0, 2, 0, 3))

    def test_terminal_death_and_day_90_survival_bonus(self) -> None:
        # Muerte por sequía extrema sin riego
        env = AgroMindEnv()
        env.reset(weather_sequence=[0] * MAX_DAYS)
        done = False
        last_info: dict[str, object] = {}
        while not done:
            next_state, _, done, last_info = env.step(0)
        self.assertIsNone(next_state)
        self.assertEqual(last_info["S"], 0)
        self.assertEqual(last_info["B"], -30.0)
        self.assertFalse(last_info["survived"])
        self.assertLess(int(last_info["day"]), MAX_DAYS)

        with self.assertRaises(RuntimeError):
            env.step(0)

        # Supervivencia hasta el día 90 con riego óptimo
        env.reset(weather_sequence=[0] * MAX_DAYS)
        # Día 1: H=50, soleado (E=8), acción 1 (5mm) -> H=47 (óptimo)
        # Días 2..90: acción 2 (10mm) o 1 (5mm) para mantenerse en [45, 75]
        for day in range(1, MAX_DAYS + 1):
            action = 1 if env.H >= 53 else 2
            next_state, reward, done, info = env.step(action)
            if day < MAX_DAYS:
                self.assertFalse(done)
                self.assertIsNotNone(next_state)
            else:
                self.assertTrue(done)
                self.assertIsNone(next_state)
                self.assertTrue(info["survived"])
                self.assertEqual(info["day"], MAX_DAYS)
                expected_bonus = 20.0 + 0.5 * float(info["G"])
                self.assertEqual(info["B"], expected_bonus)
                self.assertEqual(reward, float(info["R_diaria"]) + expected_bonus)

    def test_health_death_on_day_90_gives_death_penalty(self) -> None:
        env = AgroMindEnv()
        env.reset(weather_sequence=[0] * MAX_DAYS)
        # Ajustamos estado interno justo antes del día 90 para probar S_new == 0 en día 90
        env.t = MAX_DAYS
        env.H = 0
        env.S = 3
        next_state, reward, done, info = env.step(0)
        self.assertIsNone(next_state)
        self.assertTrue(done)
        self.assertFalse(info["survived"])
        self.assertEqual(info["S"], 0)
        self.assertEqual(info["B"], -30.0)
        self.assertEqual(reward, float(info["R_diaria"]) - 30.0)


if __name__ == "__main__":
    unittest.main()
