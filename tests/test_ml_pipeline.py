"""Smoke tests for the ML dataset generator, trainer, and evaluator."""

from __future__ import annotations

import os
import tempfile
import unittest

from src.game.metrason import MetrasonConfig, MetrasonGame, Player
from src.ml.evaluator import MLEvaluator
from src.ml.generate_data import generate_self_play_dataset
from src.ml.train_eval import train_and_evaluate


class TestMLPipeline(unittest.TestCase):
    def test_end_to_end_tiny_ml_pipeline(self) -> None:
        df = generate_self_play_dataset(
            num_episodes=20,
            base_size=7,
            mode="both",
            sample_every=2,
            seed=7,
        )
        self.assertGreater(len(df), 20)
        with tempfile.TemporaryDirectory() as tmp:
            m_dir = os.path.join(tmp, "models")
            r_dir = os.path.join(tmp, "results")
            summary = train_and_evaluate(df, models_dir=m_dir, results_dir=r_dir, random_state=7)
            self.assertIn(summary["best_model"], ("Ridge", "RandomForest", "HistGBR", "MLP"))
            best_path = os.path.join(m_dir, "best_eval_model.joblib")
            self.assertTrue(os.path.exists(best_path))
            evaluator = MLEvaluator(best_path)
            game = MetrasonGame(MetrasonConfig.original(base_size=7))
            state = game.initial_state(seed=1)
            val = evaluator(game, state, Player.ORANGE)
            self.assertGreaterEqual(val, -0.95)
            self.assertLessEqual(val, 0.95)


if __name__ == "__main__":
    unittest.main()
