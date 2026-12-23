"""Pruebas unitarias para los baselines y agentes RL tabulares en src/agents.py."""

import unittest

from src.agents import (
    FixedIrrigationAgent,
    QLearningAgent,
    RandomAgent,
    SARSAAgent,
    ThresholdAgent,
)


class TestAgents(unittest.TestCase):
    """Suite de verificación de baselines, Q-Learning y SARSA."""

    def test_unified_interface_across_all_five_agents(self) -> None:
        state = (0, 2, 0, 3)
        agents = [
            RandomAgent(seed=123),
            FixedIrrigationAgent(),
            ThresholdAgent(),
            QLearningAgent(seed=123),
            SARSAAgent(seed=123),
        ]
        for agent in agents:
            action = agent.select_action(state, H=50, eval_mode=True)
            self.assertIn(action, (0, 1, 2, 3))

    def test_baselines_behavior_and_reproducibility(self) -> None:
        fixed = FixedIrrigationAgent()
        for eval_mode in (False, True):
            self.assertEqual(fixed.select_action((0, 0, 0, 3), H=10, eval_mode=eval_mode), 1)
            self.assertEqual(fixed.select_action((2, 4, 3, 1), H=95, eval_mode=eval_mode), 1)

        threshold = ThresholdAgent()
        with self.assertRaises(ValueError):
            threshold.select_action((0, 2, 0, 3), H=None)
        self.assertEqual(threshold.select_action((0, 1, 0, 3), H=44), 2)
        self.assertEqual(threshold.select_action((0, 2, 0, 3), H=45), 0)
        self.assertEqual(threshold.select_action((0, 3, 0, 3), H=80), 0)

        rand_a = RandomAgent(seed=300_000)
        rand_b = RandomAgent(seed=300_000)
        seq_a = [rand_a.select_action((0, 2, 0, 3), eval_mode=True) for _ in range(25)]
        seq_b = [rand_b.select_action((0, 2, 0, 3), eval_mode=True) for _ in range(25)]
        self.assertEqual(seq_a, seq_b)

    def test_q_table_dimensions_and_zero_initialization(self) -> None:
        for agent_cls in (QLearningAgent, SARSAAgent):
            agent = agent_cls(seed=42)
            self.assertEqual(len(agent.q_table), 240)
            total_values = sum(len(actions) for actions in agent.q_table.values())
            self.assertEqual(total_values, 960)
            self.assertTrue(
                all(val == 0.0 for actions in agent.q_table.values() for val in actions)
            )

            arr = agent.to_numpy()
            self.assertEqual(arr.shape, (3, 5, 4, 4, 4))
            self.assertEqual(arr.size, 960)

    def test_update_validations_non_terminal_missing_inputs(self) -> None:
        state = (0, 2, 0, 3)
        next_state = (0, 1, 1, 3)

        q_agent = QLearningAgent(seed=1)
        with self.assertRaises(ValueError):
            q_agent.update(state, 1, 5.0, None, done=False)

        sarsa_agent = SARSAAgent(seed=1)
        with self.assertRaises(ValueError):
            sarsa_agent.update(state, 1, 5.0, None, 2, done=False)
        with self.assertRaises(ValueError):
            sarsa_agent.update(state, 1, 5.0, next_state, None, done=False)

    def test_numeric_updates_from_page_15(self) -> None:
        state = (0, 2, 0, 3)
        next_state = (0, 1, 1, 3)
        next_q_values = [2.0, 6.0, 4.0, 1.0]

        # Q-Learning no terminal: 2 + 0.1 * [5 + 0.95 * 6 - 2] = 2.87
        q_agent = QLearningAgent(alpha=0.1, gamma=0.95, seed=7)
        q_agent.set_q_value(state, 1, 2.0)
        for a, val in enumerate(next_q_values):
            q_agent.set_q_value(next_state, a, val)
        q_new = q_agent.update(state, 1, 5.0, next_state, done=False)
        self.assertAlmostEqual(q_new, 2.87, places=10)
        self.assertAlmostEqual(q_agent.get_q_values(state)[1], 2.87, places=10)

        # SARSA no terminal (next_action=2 -> Q=4): 2 + 0.1 * [5 + 0.95 * 4 - 2] = 2.68
        sarsa_agent = SARSAAgent(alpha=0.1, gamma=0.95, seed=7)
        sarsa_agent.set_q_value(state, 1, 2.0)
        for a, val in enumerate(next_q_values):
            sarsa_agent.set_q_value(next_state, a, val)
        sarsa_new = sarsa_agent.update(state, 1, 5.0, next_state, 2, done=False)
        self.assertAlmostEqual(sarsa_new, 2.68, places=10)
        self.assertAlmostEqual(sarsa_agent.get_q_values(state)[1], 2.68, places=10)

        # Paso terminal (r = -40): 2 + 0.1 * [-40 - 2] = -2.2
        q_agent.set_q_value(state, 0, 2.0)
        q_term = q_agent.update(state, 0, -40.0, None, done=True)
        self.assertAlmostEqual(q_term, -2.2, places=10)

        sarsa_agent.set_q_value(state, 0, 2.0)
        sarsa_term = sarsa_agent.update(state, 0, -40.0, None, None, done=True)
        self.assertAlmostEqual(sarsa_term, -2.2, places=10)

    def test_eval_mode_tie_breaking_and_immutability(self) -> None:
        state = (1, 2, 1, 2)
        tied_q = [5.0, 5.0, 2.0, 5.0]

        for agent_cls in (QLearningAgent, SARSAAgent):
            agent = agent_cls(epsilon=0.8, seed=99)
            for a, val in enumerate(tied_q):
                agent.set_q_value(state, a, val)

            rng_state_before = agent.rng.getstate()
            epsilon_before = agent.epsilon
            q_before = agent.get_q_values(state)

            for _ in range(20):
                action = agent.select_action(state, H=50, eval_mode=True)
                self.assertEqual(action, 0)

            self.assertEqual(agent.rng.getstate(), rng_state_before)
            self.assertEqual(agent.epsilon, epsilon_before)
            self.assertEqual(agent.get_q_values(state), q_before)

    def test_decay_epsilon(self) -> None:
        agent = QLearningAgent(epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995, seed=1)
        self.assertAlmostEqual(agent.decay_epsilon(), 0.995, places=10)
        self.assertAlmostEqual(agent.epsilon, 0.995, places=10)

        agent.epsilon = 0.05
        self.assertAlmostEqual(agent.decay_epsilon(), 0.05, places=10)
        self.assertAlmostEqual(agent.epsilon, 0.05, places=10)


if __name__ == "__main__":
    unittest.main()
