"""Feature extraction, hand-crafted heuristic, and move ordering for Metrason.

Note: These domain-specific helpers are plugged into the game-agnostic
``alpha_beta_cutoff_search`` as callbacks—the search module itself stays
completely abstract.
"""

from __future__ import annotations

import math
from typing import Sequence

from src.game.base import Game
from src.game.metrason import (
    Action,
    ActionType,
    CapStatus,
    MetrasonGame,
    MetrasonState,
    Player,
)

FEATURE_NAMES: list[str] = [
    "height_diff_norm",
    "my_max_height_norm",
    "opp_max_height_norm",
    "top_row_balance",
    "cap_diff_norm",
    "my_caps_norm",
    "opp_caps_norm",
    "free_caps_norm",
    "my_reserve_norm",
    "opp_reserve_norm",
    "my_onboard_cap_avg_h",
    "opp_onboard_cap_avg_h",
    "brick_diff_norm",
    "legal_slots_norm",
    "free_cap_hits_norm",
    "my_dist_to_free_cap_norm",
    "high_slots_norm",
    "to_move_is_me",
    "ply_progress",
    "my_cap_win_threat",
    "opp_cap_win_threat",
]


def extract_features(game: MetrasonGame, state: MetrasonState, player: Player) -> list[float]:
    """Extract a color-symmetric feature vector from ``player``'s perspective."""
    opp = player.opponent
    n = max(1, state.base_size)
    k = max(1, game.config.num_caps)
    total_slots = n * (n + 1) / 2.0

    my_h = state.max_height(player)
    opp_h = state.max_height(opp)
    height_diff_norm = (my_h - opp_h) / n
    my_max_height_norm = my_h / n
    opp_max_height_norm = opp_h / n

    top_row = state.highest_occupied_row()
    if top_row >= 0:
        row = state.grid[top_row]
        my_top = row.count(int(player))
        opp_top = row.count(int(opp))
        top_row_balance = (my_top - opp_top) / max(1, my_top + opp_top)
    else:
        top_row_balance = 0.0

    o_caps, p_caps = state.cap_counts()
    my_caps = o_caps if player is Player.ORANGE else p_caps
    opp_caps = p_caps if player is Player.ORANGE else o_caps
    cap_diff_norm = (my_caps - opp_caps) / k
    my_caps_norm = my_caps / k
    opp_caps_norm = opp_caps / k

    free_caps = [
        c for c in state.caps if c.status in (CapStatus.FREE_INSIDE, CapStatus.FREE_MARGIN)
    ]
    free_caps_norm = len(free_caps) / k

    my_res = state.reserve_count(player)
    opp_res = state.reserve_count(opp)
    my_reserve_norm = my_res / k
    opp_reserve_norm = opp_res / k

    my_board = [c.row + 1 for c in state.on_board_caps(player) if c.row is not None]
    opp_board = [c.row + 1 for c in state.on_board_caps(opp) if c.row is not None]
    my_onboard_cap_avg_h = (sum(my_board) / len(my_board) / n) if my_board else 0.0
    opp_onboard_cap_avg_h = (sum(opp_board) / len(opp_board) / n) if opp_board else 0.0

    o_bricks, p_bricks = state.brick_counts()
    my_bricks = o_bricks if player is Player.ORANGE else p_bricks
    opp_bricks = p_bricks if player is Player.ORANGE else o_bricks
    brick_diff_norm = (my_bricks - opp_bricks) / total_slots

    slots = game.legal_brick_slots(state)
    legal_slots_norm = len(slots) / n

    free_inside = {
        (c.row, c.col) for c in free_caps if c.status is CapStatus.FREE_INSIDE
    }
    free_margin_rows = {
        c.row for c in free_caps if c.status is CapStatus.FREE_MARGIN
    }
    hits = sum(1 for (r, c) in slots if (r, c) in free_inside or r in free_margin_rows)
    free_cap_hits_norm = min(1.0, hits / k)

    if free_caps:
        free_rows = [c.row + 1 for c in free_caps if c.row is not None]
        min_dist = min(abs(fr - my_h) for fr in free_rows)
        my_dist_to_free_cap_norm = min_dist / n
    else:
        my_dist_to_free_cap_norm = 1.0

    high_thresh = max(0, top_row - 1)
    high_slots = sum(1 for (r, _) in slots if r >= high_thresh)
    high_slots_norm = high_slots / n

    to_move_is_me = 1.0 if state.to_move is player else 0.0
    ply_progress = min(1.0, state.ply / total_slots)

    my_cap_win_threat = 1.0 if (my_caps == k - 1 and len(free_caps) > 0) else 0.0
    opp_cap_win_threat = 1.0 if (opp_caps == k - 1 and len(free_caps) > 0) else 0.0

    return [
        height_diff_norm,
        my_max_height_norm,
        opp_max_height_norm,
        top_row_balance,
        cap_diff_norm,
        my_caps_norm,
        opp_caps_norm,
        free_caps_norm,
        my_reserve_norm,
        opp_reserve_norm,
        my_onboard_cap_avg_h,
        opp_onboard_cap_avg_h,
        brick_diff_norm,
        legal_slots_norm,
        free_cap_hits_norm,
        my_dist_to_free_cap_norm,
        high_slots_norm,
        to_move_is_me,
        ply_progress,
        my_cap_win_threat,
        opp_cap_win_threat,
    ]


def heuristic_eval(game: Game, state: MetrasonState, player: Player) -> float:
    """Hand-crafted evaluation function strictly bounded inside (-0.98, +0.98).

    Terminal wins (+1.0) and losses (-1.0) are always strictly preferred over
    non-terminal heuristic estimates.
    """
    assert isinstance(game, MetrasonGame)
    if game.is_terminal(state):
        return game.utility(state, player)

    opp = player.opponent
    n = max(1, state.base_size)
    k = max(1, game.config.num_caps)

    my_h = state.max_height(player)
    opp_h = state.max_height(opp)
    height_term = (my_h - opp_h) / n

    top_row = state.highest_occupied_row()
    if top_row >= 0:
        row = state.grid[top_row]
        my_top = row.count(int(player))
        opp_top = row.count(int(opp))
        top_term = (my_top - opp_top) / max(1, my_top + opp_top)
    else:
        top_term = 0.0

    o_caps, p_caps = state.cap_counts()
    my_caps = o_caps if player is Player.ORANGE else p_caps
    opp_caps = p_caps if player is Player.ORANGE else o_caps
    cap_term = (my_caps - opp_caps) / k

    free_caps = [
        c for c in state.caps if c.status in (CapStatus.FREE_INSIDE, CapStatus.FREE_MARGIN)
    ]
    threat_term = 0.0
    if free_caps:
        if my_caps == k - 1:
            threat_term += 0.45
        if opp_caps == k - 1:
            threat_term -= 0.45

    # Reserve caps are flexible assets; very low on-board caps are liabilities
    reserve_term = (state.reserve_count(player) - state.reserve_count(opp)) * 0.12

    # Slight bonus for having more bricks on the top-most rows
    tempo_term = 0.05 if state.to_move is player else -0.05

    raw = (
        1.8 * height_term
        + 0.75 * top_term
        + 1.35 * cap_term
        + threat_term
        + reserve_term
        + tempo_term
    )
    return 0.95 * math.tanh(raw)


def metrason_move_order(
    game: Game,
    state: MetrasonState,
    actions: Sequence[Action],
) -> list[Action]:
    """Heuristic move ordering to accelerate Alpha-Beta pruning.

    Prioritizes:
      1. Capturing free caps (especially when close to a 3-cap win)
      2. Placing bricks on higher rows (and slightly closer to center)
      3. Deploying reserved caps on high rows
      4. Recalling caps (lower priority unless wall is nearly blocked)
    """
    free_inside = {
        (c.row, c.col) for c in state.caps if c.status is CapStatus.FREE_INSIDE
    }
    free_margin_rows = {
        c.row for c in state.caps if c.status is CapStatus.FREE_MARGIN
    }
    n = state.base_size

    def score(a: Action) -> float:
        if a.kind is ActionType.PLACE_BRICK:
            r, c = a.row or 0, a.col or 0
            s = r * 10.0
            if (r, c) in free_inside:
                s += 100.0
            elif r in free_margin_rows:
                s += 85.0
            center = (n - r - 1) / 2.0
            s -= abs(c - center) * 0.15
            return s
        if a.kind is ActionType.PLACE_WITH_CAP:
            r, c = a.row or 0, a.col or 0
            center = (n - r - 1) / 2.0
            return r * 10.0 + 12.0 - abs(c - center) * 0.15
        if a.kind is ActionType.RECALL_CAP:
            r = a.row or 0
            return -20.0 - r * 2.0
        return -50.0  # PASS

    return sorted(actions, key=score, reverse=True)
