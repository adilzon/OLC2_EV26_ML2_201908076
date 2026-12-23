"""Pruebas unitarias para persistencia JSON y exportación CSV en src/utils.py."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.agents import ALL_STATES, QLearningAgent, SARSAAgent
from src.utils import STATE_SCHEMA, export_rows_to_csv, load_agent, save_agent


class TestUtils(unittest.TestCase):
    """Suite de pruebas para save_agent, load_agent y export_rows_to_csv."""

    def _populate_sample_q_values(self, agent: QLearningAgent | SARSAAgent) -> None:
        for idx, state in enumerate(ALL_STATES):
            for action in range(4):
                agent.set_q_value(state, action, float((idx + 1) * 0.25 + action * 0.1))

    def test_save_and_load_q_learning_and_sarsa_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            q_agent = QLearningAgent(
                alpha=0.15,
                gamma=0.9,
                epsilon=0.25,
                epsilon_min=0.02,
                epsilon_decay=0.99,
                seed=42,
            )
            self._populate_sample_q_values(q_agent)
            q_meta = {"episodes": 2000, "config_name": "base_q"}
            q_path = save_agent(q_agent, base / "models" / "q_agent.json", metadata=q_meta)
            self.assertTrue(q_path.is_file())

            loaded_q, info_q = load_agent(q_path)
            self.assertIsInstance(loaded_q, QLearningAgent)
            np.testing.assert_allclose(loaded_q.to_numpy(), q_agent.to_numpy())
            self.assertEqual(loaded_q.alpha, 0.15)
            self.assertEqual(loaded_q.gamma, 0.9)
            self.assertEqual(loaded_q.epsilon, 0.25)
            self.assertEqual(loaded_q.epsilon_min, 0.02)
            self.assertEqual(loaded_q.epsilon_decay, 0.99)
            self.assertEqual(loaded_q.seed, 42)
            self.assertEqual(info_q["algorithm"], "q_learning")
            self.assertEqual(info_q["hyperparameters"]["seed"], 42)
            self.assertEqual(info_q["state_schema"], STATE_SCHEMA)
            self.assertEqual(info_q["metadata"], q_meta)

            for state in ALL_STATES:
                self.assertEqual(
                    loaded_q.select_action(state, eval_mode=True),
                    q_agent.select_action(state, eval_mode=True),
                )

            # Verificar también SARSA con seed=None y metadata=None
            sarsa_agent = SARSAAgent(alpha=0.2, gamma=0.95, epsilon=0.05, seed=None)
            self._populate_sample_q_values(sarsa_agent)
            sarsa_path = save_agent(sarsa_agent, base / "nested" / "sarsa.json")

            loaded_sarsa, info_sarsa = load_agent(sarsa_path)
            self.assertIsInstance(loaded_sarsa, SARSAAgent)
            np.testing.assert_allclose(loaded_sarsa.to_numpy(), sarsa_agent.to_numpy())
            self.assertIsNone(loaded_sarsa.seed)
            self.assertIsNone(info_sarsa["hyperparameters"]["seed"])
            self.assertEqual(info_sarsa["algorithm"], "sarsa")
            self.assertEqual(info_sarsa["metadata"], {})

            for state in ALL_STATES:
                self.assertEqual(
                    loaded_sarsa.select_action(state, eval_mode=True),
                    sarsa_agent.select_action(state, eval_mode=True),
                )

    def test_load_agent_rejects_corrupted_or_invalid_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            # Archivo inexistente
            with self.assertRaises(ValueError):
                load_agent(base / "no_existe.json")

            # JSON mal formado
            bad_json = base / "bad.json"
            bad_json.write_text("{invalido", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(bad_json)

            # Crear un JSON base válido para mutar caso por caso
            valid_agent = QLearningAgent(seed=7)
            valid_path = save_agent(valid_agent, base / "valid.json", metadata={"ok": True})
            valid_payload = json.loads(valid_path.read_text(encoding="utf-8"))

            # Clave superior faltante
            missing_top = dict(valid_payload)
            del missing_top["metadata"]
            p = base / "missing_top.json"
            p.write_text(json.dumps(missing_top), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(p)

            # Hiperparámetro faltante (seed)
            missing_hp = json.loads(json.dumps(valid_payload))
            del missing_hp["hyperparameters"]["seed"]
            p = base / "missing_hp.json"
            p.write_text(json.dumps(missing_hp), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(p)

            # Algoritmo inválido
            bad_algo = json.loads(json.dumps(valid_payload))
            bad_algo["algorithm"] = "dqn"
            p = base / "bad_algo.json"
            p.write_text(json.dumps(bad_algo), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(p)

            # state_schema alterado
            bad_schema = json.loads(json.dumps(valid_payload))
            bad_schema["state_schema"]["num_states"] = 120
            p = base / "bad_schema.json"
            p.write_text(json.dumps(bad_schema), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(p)

            # Forma incorrecta de q_table
            bad_shape = json.loads(json.dumps(valid_payload))
            bad_shape["q_table"][0][0][0][0] = [0.0, 0.0, 0.0]
            p = base / "bad_shape.json"
            p.write_text(json.dumps(bad_shape), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(p)

            # Valores NaN / Infinity / no numéricos (incluyendo bool)
            for bad_val, fname in (
                (float("nan"), "nan.json"),
                (float("inf"), "inf.json"),
                ("0.5", "str.json"),
                (True, "bool.json"),
            ):
                bad_q = json.loads(json.dumps(valid_payload))
                bad_q["q_table"][0][0][0][0][0] = bad_val
                p = base / fname
                p.write_text(json.dumps(bad_q), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_agent(p)

    def test_export_rows_to_csv_valid_and_strict_column_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            rows = [
                {"episode": 1, "reward": 120.5, "survived": True},
                {"episode": 2, "reward": -15.0, "survived": False},
            ]
            csv_path = export_rows_to_csv(rows, base / "reports" / "metrics.csv")
            self.assertTrue(csv_path.is_file())

            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                parsed = list(csv.DictReader(fh))
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0]["episode"], "1")
            self.assertEqual(parsed[0]["reward"], "120.5")
            self.assertEqual(parsed[1]["survived"], "False")

            # Vacío sin fieldnames -> ValueError
            with self.assertRaises(ValueError):
                export_rows_to_csv([], base / "empty_bad.csv")

            # Vacío con fieldnames explícitos -> CSV solo con encabezado
            header_only = export_rows_to_csv(
                [], base / "empty_ok.csv", fieldnames=["episode", "reward"]
            )
            self.assertEqual(header_only.read_text(encoding="utf-8").strip(), "episode,reward")

            # Fila con columna faltante respecto a la primera fila
            missing_col_rows = [
                {"episode": 1, "reward": 10.0},
                {"episode": 2},
            ]
            with self.assertRaises(ValueError):
                export_rows_to_csv(missing_col_rows, base / "missing_col.csv")

            # Fila con columna adicional respecto a fieldnames explícitos
            extra_col_rows = [
                {"episode": 1, "reward": 10.0, "extra": 99},
            ]
            with self.assertRaises(ValueError):
                export_rows_to_csv(
                    extra_col_rows,
                    base / "extra_col.csv",
                    fieldnames=["episode", "reward"],
                )


if __name__ == "__main__":
    unittest.main()
