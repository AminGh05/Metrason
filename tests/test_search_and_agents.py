"""Tests for abstract search algorithms and independent Agent classes.

Includes a tiny Tic-Tac-Toe game specifically to prove that ``minimax_search``
and ``alpha_beta_search`` are 100% game-agnostic and contain zero Metrason logic.
"""

from __future__ import annotations

import unittest
from typing import Optional

from src.agents.heuristics import FEATURE_NAMES, extract_features, heuristic_eval
from src.agents.players import AlphaBetaAgent, GreedyAgent, MinimaxAgent, RandomAgent
from src.agents.search import alpha_beta_search, minimax_search
from src.game.base import Game
from src.game.metrason import Cap, CapStatus, MetrasonConfig, MetrasonGame, MetrasonState, Player, empty_grid


class TicTacToeGame(Game[tuple[str, ...], int, str]):
    """Minimal unrelated game proving Alpha-Beta abstraction."""

    LINES = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    )

    def initial_state(self, seed: Optional[int] = None) -> tuple[str, ...]:
        return (" ",) * 9

    def to_move(self, state: tuple[str, ...]) -> str:
        return "X" if state.count("X") == state.count("O") else "O"

    def actions(self, state: tuple[str, ...]) -> list[int]:
        if self.is_terminal(state):
            return []
        return [i for i, cell in enumerate(state) if cell == " "]

    def result(self, state: tuple[str, ...], action: int) -> tuple[str, ...]:
        lst = list(state)
        lst[action] = self.to_move(state)
        return tuple(lst)

    def winner(self, state: tuple[str, ...]) -> Optional[str]:
        for a, b, c in self.LINES:
            if state[a] != " " and state[a] == state[b] == state[c]:
                return state[a]
        return None

    def is_terminal(self, state: tuple[str, ...]) -> bool:
        return self.winner(state) is not None or " " not in state

    def utility(self, state: tuple[str, ...], player: str) -> float:
        w = self.winner(state)
        if w is None:
            return 0.0
        return 1.0 if w == player else -1.0


class TestSearchAndAgents(unittest.TestCase):
    def test_alpha_beta_solves_unrelated_game_tictactoe(self) -> None:
        ttt = TicTacToeGame()
        # Near-terminal state where X must win immediately on cell 2
        board = ("X", "X", " ", "O", "O", " ", " ", " ", " ")
        mm = minimax_search(ttt, board)
        ab = alpha_beta_search(ttt, board)
        self.assertEqual(mm.value, 1.0)
        self.assertEqual(ab.value, 1.0)
        self.assertEqual(ab.action, 2)
        self.assertLessEqual(ab.nodes_expanded, mm.nodes_expanded)

        # Deeper state where Alpha-Beta must strictly prune nodes
        mid_board = ("X", " ", " ", " ", "O", " ", " ", " ", " ")
        mm2 = minimax_search(ttt, mid_board)
        ab2 = alpha_beta_search(ttt, mid_board)
        self.assertEqual(mm2.value, ab2.value)
        self.assertLess(ab2.nodes_expanded, mm2.nodes_expanded)
        self.assertGreater(ab2.nodes_pruned, 0)

    def test_minimax_and_alpha_beta_match_on_small_metrason_endgame(self) -> None:
        # Base 3 partially filled board — tiny exact search tree
        grid = (
            (int(Player.ORANGE), int(Player.PINK), int(Player.ORANGE)),
            (-1, -1),
            (-1,),
        )
        caps = (
            Cap(0, CapStatus.FREE_INSIDE, row=1, col=0),
            Cap(1, CapStatus.FREE_INSIDE, row=1, col=1),
            Cap(2, CapStatus.FREE_INSIDE, row=2, col=0),
        )
        game = MetrasonGame(MetrasonConfig.original(base_size=3, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=grid, caps=caps, to_move=Player.ORANGE)

        mm = minimax_search(game, state)
        ab = alpha_beta_search(game, state)
        self.assertEqual(mm.value, ab.value)
        self.assertLessEqual(ab.nodes_expanded, mm.nodes_expanded)

    def test_feature_vector_length_and_heuristic_bounds(self) -> None:
        game = MetrasonGame(MetrasonConfig.proposed(base_size=15))
        state = game.initial_state(seed=123)
        feats = extract_features(game, state, Player.ORANGE)
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        h = heuristic_eval(game, state, Player.ORANGE)
        self.assertGreater(h, -1.0)
        self.assertLess(h, 1.0)

    def test_agents_select_legal_actions_on_full_board(self) -> None:
        game = MetrasonGame(MetrasonConfig.original(base_size=15))
        state = game.initial_state(seed=7)
        legal = game.actions(state)
        for agent in [
            RandomAgent(seed=1),
            GreedyAgent(seed=1),
            AlphaBetaAgent(max_depth=2, use_move_ordering=True),
        ]:
            act = agent.select_action(game, state)
            self.assertIn(act, legal)

    def test_alpha_beta_agent_exact_on_tiny_endgame(self) -> None:
        grid = (
            (int(Player.ORANGE), int(Player.PINK), int(Player.ORANGE)),
            (int(Player.ORANGE), -1),
            (-1,),
        )
        caps = (
            Cap(0, CapStatus.ON_BOARD, owner=Player.ORANGE, row=1, col=0),
            Cap(1, CapStatus.FREE_INSIDE, row=1, col=1),
            Cap(2, CapStatus.FREE_INSIDE, row=2, col=0),
        )
        game = MetrasonGame(MetrasonConfig.original(base_size=3, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=grid, caps=caps, to_move=Player.ORANGE)
        mm_agent = MinimaxAgent()
        ab_agent = AlphaBetaAgent(max_depth=None, use_move_ordering=False)
        mm_act = mm_agent.select_action(game, state)
        ab_act = ab_agent.select_action(game, state)
        self.assertEqual(mm_agent.last_stats["value"], ab_agent.last_stats["value"])
        self.assertIn(mm_act, game.actions(state))
        self.assertIn(ab_act, game.actions(state))


if __name__ == "__main__":
    unittest.main()
