"""Tests for MetrasonEnv simulation environment."""

from __future__ import annotations

import unittest

from src.agents.players import AlphaBetaAgent, GreedyAgent, RandomAgent
from src.env.environment import MetrasonEnv
from src.game.metrason import MetrasonConfig, MetrasonGame, Player


class TestMetrasonEnv(unittest.TestCase):
    def test_random_vs_random_episode_terminates(self) -> None:
        game = MetrasonGame(MetrasonConfig.original(base_size=7))
        env = MetrasonEnv(game)
        agents = {
            Player.ORANGE: RandomAgent("O-Rand", seed=10),
            Player.PINK: RandomAgent("P-Rand", seed=20),
        }
        result = env.run_episode(agents, seed=99)
        self.assertGreater(result.total_plies, 0)
        self.assertEqual(len(result.history), result.total_plies)
        self.assertIn(
            result.termination_reason,
            ("all_caps_captured", "no_legal_moves", "pass", "max_no_brick_plies", "double_free_cap"),
        )

    def test_alpha_beta_vs_greedy_runs_cleanly(self) -> None:
        game = MetrasonGame(MetrasonConfig.proposed(base_size=9))
        env = MetrasonEnv(game)
        agents = {
            Player.ORANGE: AlphaBetaAgent("AB-d2", max_depth=2),
            Player.PINK: GreedyAgent("Greedy", seed=1),
        }
        result = env.run_episode(agents, seed=5)
        self.assertTrue(game.is_terminal(result.final_state))
        self.assertGreater(len(result.history), 0)
        # Verify agent stats were recorded for AB moves
        ab_steps = [r for r in result.history if r.player is Player.ORANGE]
        if ab_steps:
            self.assertIn("nodes_expanded", ab_steps[0].agent_stats)


if __name__ == "__main__":
    unittest.main()
