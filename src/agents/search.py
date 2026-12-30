"""Game-agnostic adversarial search algorithms (AIMA textbook formulation).

ZERO game-specific imports or rules live in this module. Every function operates
solely through the abstract ``Game`` interface:
    to_move, actions, result, is_terminal, utility
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, TypeVar

from src.game.base import Game

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT")
PlayerT = TypeVar("PlayerT")

EvalFn = Callable[[Game[StateT, ActionT, PlayerT], StateT, PlayerT], float]
OrderFn = Callable[
    [Game[StateT, ActionT, PlayerT], StateT, Sequence[ActionT]],
    Sequence[ActionT],
]


@dataclass
class SearchResult:
    """Decision and instrumentation returned by adversarial search."""

    action: object
    value: float
    nodes_expanded: int
    nodes_pruned: int
    max_depth_reached: int


def minimax_search(
    game: Game[StateT, ActionT, PlayerT],
    state: StateT,
) -> SearchResult:
    """Exact full-depth Minimax search (Russell & Norvig, Fig. 5.3)."""
    player = game.to_move(state)
    nodes = 0
    max_depth = 0

    def max_value(s: StateT, depth: int) -> tuple[float, Optional[ActionT]]:
        nonlocal nodes, max_depth
        nodes += 1
        if depth > max_depth:
            max_depth = depth
        if game.is_terminal(s):
            return game.utility(s, player), None

        v = -math.inf
        best_action: Optional[ActionT] = None
        for a in game.actions(s):
            v2, _ = min_value(game.result(s, a), depth + 1)
            if v2 > v:
                v, best_action = v2, a
        return v, best_action

    def min_value(s: StateT, depth: int) -> tuple[float, Optional[ActionT]]:
        nonlocal nodes, max_depth
        nodes += 1
        if depth > max_depth:
            max_depth = depth
        if game.is_terminal(s):
            return game.utility(s, player), None

        v = math.inf
        best_action: Optional[ActionT] = None
        for a in game.actions(s):
            v2, _ = max_value(game.result(s, a), depth + 1)
            if v2 < v:
                v, best_action = v2, a
        return v, best_action

    value, move = max_value(state, 0)
    if move is None:
        raise ValueError("minimax_search called on a state with no legal actions.")
    return SearchResult(
        action=move,
        value=value,
        nodes_expanded=nodes,
        nodes_pruned=0,
        max_depth_reached=max_depth,
    )


def alpha_beta_search(
    game: Game[StateT, ActionT, PlayerT],
    state: StateT,
    order_fn: Optional[OrderFn[StateT, ActionT, PlayerT]] = None,
) -> SearchResult:
    """Exact full-depth Alpha-Beta search (Russell & Norvig, Fig. 5.7)."""
    player = game.to_move(state)
    nodes = 0
    pruned = 0
    max_depth = 0

    def get_actions(s: StateT) -> Sequence[ActionT]:
        acts = game.actions(s)
        return order_fn(game, s, acts) if order_fn is not None else acts

    def max_value(s: StateT, alpha: float, beta: float, depth: int) -> tuple[float, Optional[ActionT]]:
        nonlocal nodes, pruned, max_depth
        nodes += 1
        if depth > max_depth:
            max_depth = depth
        if game.is_terminal(s):
            return game.utility(s, player), None

        v = -math.inf
        best_action: Optional[ActionT] = None
        for a in get_actions(s):
            v2, _ = min_value(game.result(s, a), alpha, beta, depth + 1)
            if v2 > v:
                v, best_action = v2, a
                alpha = max(alpha, v)
            if v >= beta:
                pruned += 1
                return v, best_action
        return v, best_action

    def min_value(s: StateT, alpha: float, beta: float, depth: int) -> tuple[float, Optional[ActionT]]:
        nonlocal nodes, pruned, max_depth
        nodes += 1
        if depth > max_depth:
            max_depth = depth
        if game.is_terminal(s):
            return game.utility(s, player), None

        v = math.inf
        best_action: Optional[ActionT] = None
        for a in get_actions(s):
            v2, _ = max_value(game.result(s, a), alpha, beta, depth + 1)
            if v2 < v:
                v, best_action = v2, a
                beta = min(beta, v)
            if v <= alpha:
                pruned += 1
                return v, best_action
        return v, best_action

    value, move = max_value(state, -math.inf, math.inf, 0)
    if move is None:
        raise ValueError("alpha_beta_search called on a state with no legal actions.")
    return SearchResult(
        action=move,
        value=value,
        nodes_expanded=nodes,
        nodes_pruned=pruned,
        max_depth_reached=max_depth,
    )


def alpha_beta_cutoff_search(
    game: Game[StateT, ActionT, PlayerT],
    state: StateT,
    max_depth: int,
    eval_fn: EvalFn[StateT, ActionT, PlayerT],
    order_fn: Optional[OrderFn[StateT, ActionT, PlayerT]] = None,
) -> SearchResult:
    """Depth-limited Alpha-Beta search with a pluggable evaluation function.

    Follows the textbook cutoff formulation: stops descending when
    ``game.is_terminal(s)`` or ``depth >= max_depth``.
    """
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")

    player = game.to_move(state)
    nodes = 0
    pruned = 0
    depth_seen = 0

    def get_actions(s: StateT) -> Sequence[ActionT]:
        acts = game.actions(s)
        return order_fn(game, s, acts) if order_fn is not None else acts

    def max_value(s: StateT, alpha: float, beta: float, depth: int) -> tuple[float, Optional[ActionT]]:
        nonlocal nodes, pruned, depth_seen
        nodes += 1
        if depth > depth_seen:
            depth_seen = depth
        if game.is_terminal(s):
            return game.utility(s, player), None
        if depth >= max_depth:
            return float(eval_fn(game, s, player)), None

        v = -math.inf
        best_action: Optional[ActionT] = None
        for a in get_actions(s):
            v2, _ = min_value(game.result(s, a), alpha, beta, depth + 1)
            if v2 > v:
                v, best_action = v2, a
                alpha = max(alpha, v)
            if v >= beta:
                pruned += 1
                return v, best_action
        return v, best_action

    def min_value(s: StateT, alpha: float, beta: float, depth: int) -> tuple[float, Optional[ActionT]]:
        nonlocal nodes, pruned, depth_seen
        nodes += 1
        if depth > depth_seen:
            depth_seen = depth
        if game.is_terminal(s):
            return game.utility(s, player), None
        if depth >= max_depth:
            return float(eval_fn(game, s, player)), None

        v = math.inf
        best_action: Optional[ActionT] = None
        for a in get_actions(s):
            v2, _ = max_value(game.result(s, a), alpha, beta, depth + 1)
            if v2 < v:
                v, best_action = v2, a
                beta = min(beta, v)
            if v <= alpha:
                pruned += 1
                return v, best_action
        return v, best_action

    value, move = max_value(state, -math.inf, math.inf, 0)
    if move is None:
        raise ValueError("alpha_beta_cutoff_search called on a state with no legal actions.")
    return SearchResult(
        action=move,
        value=value,
        nodes_expanded=nodes,
        nodes_pruned=pruned,
        max_depth_reached=depth_seen,
    )
