"""Concrete Agent implementations (independent of Environment)."""

from __future__ import annotations

import random
from typing import Callable, Optional

from src.game.base import Game
from src.game.metrason import Action, ActionType, CapStatus, MetrasonGame, MetrasonState, Player

from .base import Agent
from .heuristics import heuristic_eval, metrason_move_order
from .search import EvalFn, OrderFn, alpha_beta_cutoff_search, alpha_beta_search, minimax_search


class RandomAgent(Agent):
    """Selects uniformly at random among legal actions."""

    def __init__(self, name: str = "Random", seed: Optional[int] = None) -> None:
        super().__init__(name)
        self._seed = seed
        self._rng = random.Random(seed)

    def select_action(self, game: Game, state):
        acts = game.actions(state)
        if not acts:
            raise ValueError("No legal actions available.")
        choice = self._rng.choice(acts)
        self.last_stats = {"branching_factor": len(acts)}
        return choice


class GreedyAgent(Agent):
    """Rule-based greedy agent for Metrason.

    Strategy:
      1. Take any immediately winning move (e.g. 3rd cap).
      2. Capture any free cap immediately reachable on the highest row.
      3. Place a brick on the highest legal row (breaking ties toward center).
      4. If no brick moves remain, PASS if winning on height, else recall lowest cap.
    """

    def __init__(self, name: str = "Greedy", seed: Optional[int] = None) -> None:
        super().__init__(name)
        self._rng = random.Random(seed)

    def select_action(self, game: Game, state: MetrasonState) -> Action:
        assert isinstance(game, MetrasonGame)
        player = game.to_move(state)
        acts = game.actions(state)
        if not acts:
            raise ValueError("No legal actions available.")

        # 1. Check for immediate terminal win
        for a in acts:
            nxt = game.result(state, a)
            if game.is_terminal(nxt) and game.winner(nxt) is player:
                self.last_stats = {"reason": "immediate_win", "branching_factor": len(acts)}
                return a

        free_inside = {
            (c.row, c.col) for c in state.caps if c.status is CapStatus.FREE_INSIDE
        }
        free_margin_rows = {
            c.row for c in state.caps if c.status is CapStatus.FREE_MARGIN
        }
        n = state.base_size

        def score(a: Action) -> tuple[float, float, float]:
            if a.kind is ActionType.PLACE_BRICK:
                r, c = a.row or 0, a.col or 0
                is_cap = 1.0 if ((r, c) in free_inside or r in free_margin_rows) else 0.0
                center = (n - r - 1) / 2.0
                return (2.0 + is_cap, float(r), -abs(c - center) + self._rng.uniform(-0.05, 0.05))
            if a.kind is ActionType.PLACE_WITH_CAP:
                r, c = a.row or 0, a.col or 0
                center = (n - r - 1) / 2.0
                # Redeploy reserved cap near higher rows to block opponent
                bonus = 0.25 if r >= max(1, state.highest_occupied_row() - 1) else -0.25
                return (2.0 + bonus, float(r), -abs(c - center))
            if a.kind is ActionType.PASS:
                # Pass if strictly winning on height
                if game.winner(game.result(state, a)) is player:
                    return (1.5, 0.0, 0.0)
                return (-1.0, 0.0, 0.0)
            # RECALL_CAP: prefer recalling lowest cap when forced
            r = a.row or 0
            return (0.0, -float(r), 0.0)

        best = max(acts, key=score)
        self.last_stats = {"branching_factor": len(acts)}
        return best


class MinimaxAgent(Agent):
    """Agent powered by exact textbook Minimax search."""

    def __init__(self, name: str = "Minimax") -> None:
        super().__init__(name)

    def select_action(self, game: Game, state):
        res = minimax_search(game, state)
        self.last_stats = {
            "value": res.value,
            "nodes_expanded": res.nodes_expanded,
            "nodes_pruned": res.nodes_pruned,
            "max_depth_reached": res.max_depth_reached,
        }
        return res.action


class AlphaBetaAgent(Agent):
    """Agent powered by game-agnostic Alpha-Beta search.

    - If ``max_depth is None``: runs exact full-depth ``alpha_beta_search``.
    - If ``max_depth`` is an integer: runs ``alpha_beta_cutoff_search`` using
      the supplied ``eval_fn`` (defaults to ``heuristic_eval``).
    """

    def __init__(
        self,
        name: str = "AlphaBeta",
        max_depth: Optional[int] = 3,
        eval_fn: Optional[EvalFn] = None,
        use_move_ordering: bool = True,
        order_fn: Optional[OrderFn] = None,
    ) -> None:
        super().__init__(name)
        self.max_depth = max_depth
        self.eval_fn = eval_fn if eval_fn is not None else heuristic_eval
        self.use_move_ordering = use_move_ordering
        self.order_fn = order_fn

    def select_action(self, game: Game, state):
        chosen_order = None
        if self.use_move_ordering:
            chosen_order = self.order_fn
            if chosen_order is None and isinstance(game, MetrasonGame):
                chosen_order = metrason_move_order

        if self.max_depth is None:
            res = alpha_beta_search(game, state, order_fn=chosen_order)
        else:
            res = alpha_beta_cutoff_search(
                game,
                state,
                max_depth=self.max_depth,
                eval_fn=self.eval_fn,
                order_fn=chosen_order,
            )

        self.last_stats = {
            "value": res.value,
            "nodes_expanded": res.nodes_expanded,
            "nodes_pruned": res.nodes_pruned,
            "max_depth_reached": res.max_depth_reached,
        }
        return res.action


class HumanAgent(Agent):
    """Human player agent driven by a prompt callback (default: stdin CLI)."""

    def __init__(
        self,
        name: str = "Human",
        chooser: Optional[Callable[[Game, object, list], object]] = None,
    ) -> None:
        super().__init__(name)
        self._chooser = chooser

    def select_action(self, game: Game, state):
        acts = list(game.actions(state))
        if not acts:
            raise ValueError("No legal actions available.")
        if self._chooser is not None:
            return self._chooser(game, state, acts)

        print(f"\n[{self.name}] Legal actions ({len(acts)}):")
        for idx, act in enumerate(acts):
            print(f"  {idx:2d}: {act}")
        while True:
            raw = input("Choose action index: ").strip()
            if raw.isdigit() and 0 <= int(raw) < len(acts):
                return acts[int(raw)]
            print("Invalid index. Please enter a number from the list.")
