"""Pruebas unitarias para entrenamiento y evaluación en src/train_eval.py."""

import copy
import unittest

import numpy as np

from src.agents import QLearningAgent, RandomAgent, SARSAAgent
from src.train_eval import evaluate_agents, run_episode_eval, train_agent


class _SpySARSAAgent(SARSAAgent):
    """Subclase espía para verificar correspondencia exacta acción-actualización en SARSA."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.selected_actions_in_loop: list[int] = []
        self.update_actions: list[tuple[int, int | None, bool]] = []
        self.decay_calls: int = 0

    def select_action(self, state, H=None, eval_mode: bool = False) -> int:
        action = super().select_action(state, H=H, eval_mode=eval_mode)
        self.selected_actions_in_loop.append(action)
        return action

    def update(self, state, action, reward, next_state, next_action, done: bool) -> float:
        self.update_actions.append((action, next_action, done))
        return super().update(state, action, reward, next_state, next_action, done)

    def decay_epsilon(self) -> float:
        self.decay_calls += 1
        return super().decay_epsilon()


class _SpyQLearningAgent(QLearningAgent):
    """Subclase espía para contar llamadas a decay_epsilon en Q-Learning."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.decay_calls: int = 0

    def decay_epsilon(self) -> float:
        self.decay_calls += 1
        return super().decay_epsilon()


class TestTrainEval(unittest.TestCase):
    """Suite de verificación de invariantes de entrenamiento y evaluación."""

    def test_sarsa_executes_exact_next_action_used_in_update(self) -> None:
        agent = _SpySARSAAgent(seed=123, epsilon=0.6)
        rows = train_agent(agent, episodes=3, config_name="test_sarsa", climate_seed_start=50)
        self.assertEqual(len(rows), 3)

        # Verificar paso a paso dentro de cada episodio mediante los conteos acumulados
        offset = 0
        for row in rows:
            days = int(row["days_executed"])
            ep_updates = agent.update_actions[offset : offset + days]
            ep_selected = agent.selected_actions_in_loop[offset : offset + days]

            for step_idx in range(days):
                act_used, next_act_used, done = ep_updates[step_idx]
                self.assertEqual(act_used, ep_selected[step_idx])
                if step_idx < days - 1:
                    self.assertFalse(done)
                    self.assertIsNotNone(next_act_used)
                    # La next_action de update(t) debe ser la acción ejecutada en step(t+1)
                    self.assertEqual(next_act_used, ep_updates[step_idx + 1][0])
                    self.assertEqual(next_act_used, ep_selected[step_idx + 1])
                else:
                    self.assertTrue(done)
                    self.assertIsNone(next_act_used)

            offset += days

    def test_decay_epsilon_called_once_per_episode(self) -> None:
        q_agent = _SpyQLearningAgent(seed=10)
        train_agent(q_agent, episodes=5, config_name="spy_q", climate_seed_start=0)
        self.assertEqual(q_agent.decay_calls, 5)
        self.assertAlmostEqual(q_agent.epsilon, 1.0 * (0.995**5), places=10)

        sarsa_agent = _SpySARSAAgent(seed=10)
        train_agent(sarsa_agent, episodes=5, config_name="spy_sarsa", climate_seed_start=0)
        self.assertEqual(sarsa_agent.decay_calls, 5)
        self.assertAlmostEqual(sarsa_agent.epsilon, 1.0 * (0.995**5), places=10)

    def test_evaluation_does_not_modify_q_table_or_rng(self) -> None:
        for agent_cls in (QLearningAgent, SARSAAgent):
            agent = agent_cls(seed=77)
            train_agent(agent, episodes=10, config_name="pretrain", climate_seed_start=0)

            q_before = agent.to_numpy().copy()
            rng_before = copy.deepcopy(agent.rng.getstate())
            eps_before = agent.epsilon

            summary, trace = run_episode_eval(agent, climate_seed=100_000, agent_name="RL")
            self.assertEqual(summary["days_executed"], len(trace))
            np.testing.assert_array_equal(agent.to_numpy(), q_before)
            self.assertEqual(agent.rng.getstate(), rng_before)
            self.assertEqual(agent.epsilon, eps_before)

            eval_summary, per_season, full_trace = evaluate_agents(
                {
                    "RL": lambda _s, a=agent: a,
                    "Aleatorio": lambda s: RandomAgent(seed=s + 300_000),
                },
                seeds=[100_000, 100_001],
            )
            self.assertEqual(len(eval_summary), 2)
            self.assertEqual(len(per_season), 4)
            self.assertGreater(len(full_trace), 0)
            np.testing.assert_array_equal(agent.to_numpy(), q_before)
            self.assertEqual(agent.rng.getstate(), rng_before)
            self.assertEqual(agent.epsilon, eps_before)

    def test_reproducibility_with_same_seed_in_train_and_eval(self) -> None:
        for agent_cls in (QLearningAgent, SARSAAgent):
            a1 = agent_cls(seed=99)
            a2 = agent_cls(seed=99)

            rows1 = train_agent(a1, episodes=15, config_name="repro", climate_seed_start=0)
            rows2 = train_agent(a2, episodes=15, config_name="repro", climate_seed_start=0)

            self.assertEqual(rows1, rows2)
            np.testing.assert_array_equal(a1.to_numpy(), a2.to_numpy())

            sum1, seasons1, trace1 = evaluate_agents(
                {"Agent": lambda _s, a=a1: a},
                seeds=[200_000, 200_001, 200_002],
            )
            sum2, seasons2, trace2 = evaluate_agents(
                {"Agent": lambda _s, a=a2: a},
                seeds=[200_000, 200_001, 200_002],
            )
            self.assertEqual(sum1, sum2)
            self.assertEqual(seasons1, seasons2)
            self.assertEqual(trace1, trace2)


if __name__ == "__main__":
    unittest.main()
