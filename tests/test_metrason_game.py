"""Unit tests for MetrasonGame rules (original and proposed variants)."""

from __future__ import annotations

import unittest

from src.game.metrason import (
    Action,
    ActionType,
    Cap,
    CapStatus,
    MetrasonConfig,
    MetrasonGame,
    MetrasonState,
    Player,
    empty_grid,
)


class TestMetrasonGame(unittest.TestCase):
    def test_initial_state_original(self) -> None:
        game = MetrasonGame(MetrasonConfig.original())
        state = game.initial_state(seed=42)
        self.assertEqual(state.base_size, 15)
        self.assertEqual(len(state.caps), 3)
        self.assertEqual(state.highest_occupied_row(), -1)
        self.assertEqual(len(game.actions(state)), 15)
        # All caps start free
        for cap in state.caps:
            self.assertIn(cap.status, (CapStatus.FREE_INSIDE, CapStatus.FREE_MARGIN))
            self.assertIsNone(cap.owner)

    def test_initial_state_symmetric_no_ground_caps(self) -> None:
        game = MetrasonGame(MetrasonConfig.proposed(base_size=15, num_caps=3))
        for seed in range(25):
            state = game.initial_state(seed=seed)
            for cap in state.caps:
                self.assertGreaterEqual(cap.row, 1)
            # Must have 1 center cap and 2 mirrored caps
            inside = [c for c in state.caps if c.status is CapStatus.FREE_INSIDE]
            margin = [c for c in state.caps if c.status is CapStatus.FREE_MARGIN]
            if len(margin) == 2:
                self.assertEqual(margin[0].row, margin[1].row)
                self.assertEqual(margin[0].side + margin[1].side, 0)
            else:
                self.assertEqual(len(inside), 3)
                rows = [c.row for c in inside]
                pair_row = max(set(rows), key=rows.count)
                pair = [c for c in inside if c.row == pair_row]
                self.assertEqual(len(pair), 2)
                width = 15 - pair_row
                self.assertEqual(pair[0].col + pair[1].col, width - 1)

    def test_masonry_stacking_rule(self) -> None:
        game = MetrasonGame(MetrasonConfig.original(base_size=5, starting_player=Player.ORANGE))
        state = MetrasonState(grid=empty_grid(5), caps=(), to_move=Player.ORANGE)
        # Cannot place on row 1 initially
        self.assertNotIn((1, 0), game.legal_brick_slots(state))
        state = game.result(state, Action.place_brick(0, 0))
        self.assertNotIn((1, 0), game.legal_brick_slots(state))
        state = game.result(state, Action.place_brick(0, 1))
        # Now (1, 0) is supported by (0, 0) and (0, 1)
        self.assertIn((1, 0), game.legal_brick_slots(state))

    def test_cap_blocks_adjacent_and_upper_support(self) -> None:
        caps = (Cap(0, CapStatus.FREE_INSIDE, row=0, col=2),)
        game = MetrasonGame(MetrasonConfig.original(base_size=5, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=empty_grid(5), caps=caps, to_move=Player.ORANGE)

        state = game.result(state, Action.place_brick(0, 2))
        self.assertEqual(state.caps[0].status, CapStatus.ON_BOARD)
        self.assertEqual(state.caps[0].owner, Player.ORANGE)

        # Adjacent left (0,1) and right (0,3) must be forbidden
        legal_slots = game.legal_brick_slots(state)
        self.assertNotIn((0, 1), legal_slots)
        self.assertNotIn((0, 3), legal_slots)
        self.assertIn((0, 0), legal_slots)
        self.assertIn((0, 4), legal_slots)

    def test_inside_cap_priority_over_margin_cap(self) -> None:
        caps = (
            Cap(0, CapStatus.FREE_INSIDE, row=0, col=2),
            Cap(1, CapStatus.FREE_MARGIN, row=0, side=-1),
        )
        game = MetrasonGame(MetrasonConfig.original(base_size=5, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=empty_grid(5), caps=caps, to_move=Player.ORANGE)
        state = game.result(state, Action.place_brick(0, 2))

        # Only inside cap captured; margin cap stays free
        self.assertEqual(state.caps[0].status, CapStatus.ON_BOARD)
        self.assertEqual(state.caps[0].owner, Player.ORANGE)
        self.assertEqual(state.caps[1].status, CapStatus.FREE_MARGIN)
        self.assertIsNone(state.caps[1].owner)

    def test_double_free_cap_win_variant(self) -> None:
        caps = (
            Cap(0, CapStatus.FREE_INSIDE, row=0, col=2),
            Cap(1, CapStatus.FREE_MARGIN, row=0, side=1),
            Cap(2, CapStatus.FREE_INSIDE, row=2, col=1),
        )
        cfg = MetrasonConfig.original(
            base_size=5,
            num_caps=3,
            starting_player=Player.ORANGE,
            allow_double_free_cap_win=True,
        )
        game = MetrasonGame(cfg)
        state = MetrasonState(grid=empty_grid(5), caps=caps, to_move=Player.ORANGE)
        state = game.result(state, Action.place_brick(0, 2))
        self.assertTrue(game.is_terminal(state))
        self.assertEqual(game.winner(state), Player.ORANGE)
        self.assertEqual(game.termination_reason(state), "double_free_cap")

    def test_recall_and_redeploy_cap(self) -> None:
        caps = (Cap(0, CapStatus.FREE_INSIDE, row=0, col=2),)
        game = MetrasonGame(MetrasonConfig.original(base_size=5, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=empty_grid(5), caps=caps, to_move=Player.ORANGE)
        # Orange captures cap at (0, 2)
        state = game.result(state, Action.place_brick(0, 2))
        # Pink plays at (0, 0)
        state = game.result(state, Action.place_brick(0, 0))
        # Orange recalls cap at (0, 2)
        state = game.result(state, Action.recall_cap(0, 2))
        self.assertEqual(state.caps[0].status, CapStatus.IN_RESERVE)
        self.assertEqual(state.reserve_count(Player.ORANGE), 1)
        # Brick stays underneath!
        self.assertEqual(state.grid[0][2], int(Player.ORANGE))
        # Now Pink CAN place at (0, 1) (no longer blocked!)
        self.assertIn((0, 1), game.legal_brick_slots(state))
        state = game.result(state, Action.place_brick(0, 1))
        # Orange can redeploy reserved cap onto (1, 0)
        self.assertIn(Action.place_with_cap(1, 0), game.actions(state))
        state = game.result(state, Action.place_with_cap(1, 0))
        self.assertEqual(state.caps[0].status, CapStatus.ON_BOARD)
        self.assertEqual((state.caps[0].row, state.caps[0].col), (1, 0))

    def test_cannot_redeploy_onto_free_cap_slot(self) -> None:
        caps = (
            Cap(0, CapStatus.IN_RESERVE, owner=Player.ORANGE),
            Cap(1, CapStatus.FREE_INSIDE, row=0, col=1),
            Cap(2, CapStatus.FREE_MARGIN, row=2, side=-1),
        )
        game = MetrasonGame(MetrasonConfig.original(base_size=5, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=empty_grid(5), caps=caps, to_move=Player.ORANGE)
        self.assertNotIn(Action.place_with_cap(0, 1), game.actions(state))
        self.assertIn(Action.place_with_cap(0, 0), game.actions(state))

    def test_three_cap_immediate_win(self) -> None:
        caps = (
            Cap(0, CapStatus.ON_BOARD, owner=Player.ORANGE, row=0, col=0),
            Cap(1, CapStatus.IN_RESERVE, owner=Player.ORANGE),
            Cap(2, CapStatus.FREE_MARGIN, row=0, side=1),
        )
        game = MetrasonGame(MetrasonConfig.original(base_size=5, num_caps=3, starting_player=Player.ORANGE))
        grid = [list(r) for r in empty_grid(5)]
        grid[0][0] = int(Player.ORANGE)
        state = MetrasonState(grid=tuple(tuple(r) for r in grid), caps=caps, to_move=Player.ORANGE)
        state = game.result(state, Action.place_brick(0, 3))
        self.assertTrue(game.is_terminal(state))
        self.assertEqual(game.winner(state), Player.ORANGE)
        self.assertEqual(game.termination_reason(state), "all_caps_captured")
        self.assertEqual(game.utility(state, Player.ORANGE), 1.0)
        self.assertEqual(game.utility(state, Player.PINK), -1.0)

    def test_endgame_pass_vs_recall(self) -> None:
        # Base 3: ground filled, Orange has cap at (0, 1) blocking all row 1 moves
        grid = (
            (int(Player.ORANGE), int(Player.ORANGE), int(Player.PINK)),
            (-1, -1),
            (-1,),
        )
        caps = (
            Cap(0, CapStatus.ON_BOARD, owner=Player.ORANGE, row=0, col=1),
            Cap(1, CapStatus.FREE_INSIDE, row=2, col=0),
            Cap(2, CapStatus.FREE_MARGIN, row=2, side=1),
        )
        game = MetrasonGame(MetrasonConfig.original(base_size=3, num_caps=3, starting_player=Player.ORANGE))
        state = MetrasonState(grid=grid, caps=caps, to_move=Player.ORANGE)
        acts = game.actions(state)
        self.assertEqual(len(game.legal_brick_slots(state)), 0)
        self.assertIn(Action.recall_cap(0, 1), acts)
        self.assertIn(Action.pass_turn(), acts)
        ended = game.result(state, Action.pass_turn())
        self.assertTrue(game.is_terminal(ended))
        self.assertEqual(game.termination_reason(ended), "pass")
        # Both Orange and Pink are on row 0 -> draw under original rules
        self.assertIsNone(game.winner(ended))

    def test_proposed_tie_break_by_caps(self) -> None:
        grid = (
            (int(Player.ORANGE), int(Player.PINK), int(Player.ORANGE)),
            (int(Player.ORANGE), int(Player.PINK)),
            (-1,),
        )
        caps = (
            Cap(0, CapStatus.ON_BOARD, owner=Player.ORANGE, row=1, col=0),
            Cap(1, CapStatus.IN_RESERVE, owner=Player.ORANGE),
            Cap(2, CapStatus.ON_BOARD, owner=Player.PINK, row=1, col=1),
        )
        orig = MetrasonGame(MetrasonConfig.original(base_size=3, num_caps=3))
        prop = MetrasonGame(MetrasonConfig.proposed(base_size=3, num_caps=3))
        state = MetrasonState(grid=grid, caps=caps, to_move=Player.PINK, passed=True)
        self.assertIsNone(orig.winner(state))
        self.assertEqual(prop.winner(state), Player.ORANGE)

    def test_recall_limit_enforced(self) -> None:
        caps = (Cap(0, CapStatus.ON_BOARD, owner=Player.ORANGE, row=0, col=0),)
        grid = [list(r) for r in empty_grid(5)]
        grid[0][0] = int(Player.ORANGE)
        game = MetrasonGame(MetrasonConfig.proposed(base_size=5, num_caps=3, max_recalls_per_player=1))
        state = MetrasonState(
            grid=tuple(tuple(r) for r in grid),
            caps=caps,
            to_move=Player.ORANGE,
            recalls_used=(1, 0),
        )
        recall_actions = [a for a in game.actions(state) if a.kind is ActionType.RECALL_CAP]
        self.assertEqual(recall_actions, [])

    def test_render_outputs_valid_text(self) -> None:
        game = MetrasonGame(MetrasonConfig.original(base_size=5))
        state = game.initial_state(seed=7)
        rendered = game.render(state)
        self.assertIn("Ply 0", rendered)
        self.assertIn("r04", rendered)
        self.assertIn("r00", rendered)


if __name__ == "__main__":
    unittest.main()
