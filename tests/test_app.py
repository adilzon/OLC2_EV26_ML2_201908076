"""Pruebas unitarias para la lógica de simulación y guardado seguro en app.py."""

import copy
import re
from pathlib import Path
import tempfile
import unittest

import numpy as np

from app import (
    build_simulation_agent,
    create_simulation_state,
    render_crop_svg,
    run_full_simulation,
    save_trained_agent_safe,
    step_simulation,
)
from src.agents import QLearningAgent, SARSAAgent
from src.train_eval import train_agent
from src.utils import load_agent, save_agent


class TestAppSimulationLogic(unittest.TestCase):
    """Verifica equivalencia paso a paso vs temporada completa e invariancia de Q."""

    def test_step_by_step_matches_full_season_for_all_five_agents(self) -> None:
        climate_seed = 200_000
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            q_trained = QLearningAgent(seed=42)
            train_agent(q_trained, episodes=5, config_name="tmp_q", climate_seed_start=0)
            q_path = save_agent(q_trained, tmp / "q_tmp.json")
            q_loaded, _ = load_agent(q_path)

            sarsa_trained = SARSAAgent(seed=42)
            train_agent(sarsa_trained, episodes=5, config_name="tmp_s", climate_seed_start=0)
            s_path = save_agent(sarsa_trained, tmp / "s_tmp.json")
            s_loaded, _ = load_agent(s_path)

            agent_cases = [
                ("Aleatorio", None),
                ("Riego fijo", None),
                ("Riego por umbral", None),
                ("Q-Learning", q_loaded),
                ("SARSA", s_loaded),
            ]

            for agent_name, loaded in agent_cases:
                agent_step = build_simulation_agent(agent_name, climate_seed, loaded)
                agent_full = build_simulation_agent(agent_name, climate_seed, loaded)

                sim_step = create_simulation_state(agent_step, agent_name, climate_seed)
                while not sim_step["done"]:
                    step_simulation(sim_step)

                sim_full = create_simulation_state(agent_full, agent_name, climate_seed)
                run_full_simulation(sim_full)

                self.assertTrue(sim_step["done"])
                self.assertTrue(sim_full["done"])
                self.assertEqual(sim_step["survived"], sim_full["survived"])
                self.assertEqual(sim_step["last_step"], sim_full["last_step"])
                self.assertEqual(sim_step["trace_rows"], sim_full["trace_rows"])

                # Avanzar cuando ya finalizó debe quedar bloqueado
                with self.assertRaises(RuntimeError):
                    step_simulation(sim_step)
                with self.assertRaises(RuntimeError):
                    run_full_simulation(sim_full)

    def test_simulation_evaluation_does_not_modify_q_or_rng(self) -> None:
        q_agent = QLearningAgent(seed=11, epsilon=0.4)
        train_agent(q_agent, episodes=8, config_name="eval_check_q", climate_seed_start=0)

        sarsa_agent = SARSAAgent(seed=11, epsilon=0.4)
        train_agent(sarsa_agent, episodes=8, config_name="eval_check_s", climate_seed_start=0)

        for name, rl_agent in (("Q-Learning", q_agent), ("SARSA", sarsa_agent)):
            q_before = rl_agent.to_numpy().copy()
            rng_before = copy.deepcopy(rl_agent.rng.getstate())
            eps_before = rl_agent.epsilon

            # Paso a paso
            sim = create_simulation_state(rl_agent, name, climate_seed=200_005)
            for _ in range(10):
                if not sim["done"]:
                    step_simulation(sim)
            # Completar resto de la temporada
            if not sim["done"]:
                run_full_simulation(sim)

            np.testing.assert_array_equal(rl_agent.to_numpy(), q_before)
            self.assertEqual(rl_agent.rng.getstate(), rng_before)
            self.assertEqual(rl_agent.epsilon, eps_before)

    def test_save_trained_agent_safe_protects_best_models(self) -> None:
        agent = QLearningAgent(seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            for protected_name in ("q_learning_best.json", "sarsa_best.json"):
                with self.assertRaises(ValueError):
                    save_trained_agent_safe(agent, base / protected_name)

            ok_path = save_trained_agent_safe(agent, base / "q_learning_custom.json")
            self.assertTrue(ok_path.is_file())

    def test_render_crop_svg_never_overlaps_hud_text_at_max_growth(self) -> None:
        svg = render_crop_svg(
            growth=180.0,
            health=100,
            humidity=60,
            weather_code=0,
            done=True,
            survived=True,
        )
        text_ys = [int(y) for y in re.findall(r'<text x="[^"]+" y="(\d+)"', svg)]
        self.assertEqual(len(text_ys), 2)
        max_text_y = max(text_ys)

        # Extraer rectángulos del follaje (rx="3") y tallo (width="10")
        canopy_ys = [int(y) for y in re.findall(r'<rect x="[^"]+" y="(\d+)"[^>]+rx="3"', svg)]
        self.assertEqual(len(canopy_ys), 2)
        self.assertGreater(min(canopy_ys), max_text_y + 15)


if __name__ == "__main__":
    unittest.main()
