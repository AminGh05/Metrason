"""Simulation Environment (Env) for running two-player Metrason episodes.

Cleanly separates the simulation loop, turn logging, timing, and callbacks
from both game rules (``Game``) and decision-making agents (``Agent``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

from src.agents.base import Agent
from src.game.metrason import Action, MetrasonGame, MetrasonState, Player


@dataclass
class StepRecord:
    """Log entry produced after each executed turn."""

    ply: int
    player: Player
    action: Action
    decision_time_ms: float
    agent_stats: dict[str, Any] = field(default_factory=dict)
    state_after: Optional[MetrasonState] = None


@dataclass
class EpisodeResult:
    """Summary of a completed game episode."""

    winner: Optional[Player]
    termination_reason: str
    final_state: MetrasonState
    total_plies: int
    orange_max_height: int
    pink_max_height: int
    orange_caps: int
    pink_caps: int
    orange_bricks: int
    pink_bricks: int
    history: list[StepRecord]
    seed: Optional[int] = None


class MetrasonEnv:
    """Step-based simulation environment wrapping a ``MetrasonGame``."""

    def __init__(self, game: MetrasonGame) -> None:
        self.game = game
        self.state: Optional[MetrasonState] = None
        self.history: list[StepRecord] = []
        self._seed: Optional[int] = None

    def reset(self, seed: Optional[int] = None) -> MetrasonState:
        """Reset the environment to a fresh initial state."""
        self._seed = seed
        self.state = self.game.initial_state(seed=seed)
        self.history = []
        return self.state

    def current_player(self) -> Player:
        if self.state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return self.game.to_move(self.state)

    def legal_actions(self) -> list[Action]:
        if self.state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return self.game.actions(self.state)

    def is_done(self) -> bool:
        if self.state is None:
            return False
        return self.game.is_terminal(self.state)

    def step(
        self,
        action: Action,
        decision_time_ms: float = 0.0,
        agent_stats: Optional[dict[str, Any]] = None,
    ) -> tuple[MetrasonState, bool, dict[str, Any]]:
        """Execute one player action and advance the simulation."""
        if self.state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        if self.game.is_terminal(self.state):
            raise RuntimeError("Cannot step in a terminal state.")

        player = self.game.to_move(self.state)
        next_state = self.game.result(self.state, action)
        record = StepRecord(
            ply=next_state.ply,
            player=player,
            action=action,
            decision_time_ms=decision_time_ms,
            agent_stats=dict(agent_stats) if agent_stats else {},
            state_after=next_state,
        )
        self.state = next_state
        self.history.append(record)

        done = self.game.is_terminal(next_state)
        info = {
            "termination_reason": self.game.termination_reason(next_state) if done else None,
            "winner": self.game.winner(next_state) if done else None,
            "record": record,
        }
        return next_state, done, info

    def run_episode(
        self,
        agents: Mapping[Player, Agent[MetrasonState, Action, Player]],
        seed: Optional[int] = None,
        on_step: Optional[Callable[[MetrasonState, StepRecord], None]] = None,
        max_plies: int = 500,
    ) -> EpisodeResult:
        """Run a full game episode between two independent agents."""
        state = self.reset(seed=seed)
        reason = "in_progress"

        while True:
            term_reason = self.game.termination_reason(state)
            if term_reason is not None:
                reason = term_reason
                break
            if state.ply >= max_plies:
                reason = "max_plies"
                break

            player = self.game.to_move(state)
            agent = agents[player]

            t0 = time.perf_counter()
            action = agent.select_action(self.game, state)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            stats = dict(getattr(agent, "last_stats", {}))

            state, done, info = self.step(
                action,
                decision_time_ms=elapsed_ms,
                agent_stats=stats,
            )
            if on_step is not None:
                on_step(state, info["record"])
            if done:
                reason = info["termination_reason"] or "terminal"
                break

        o_caps, p_caps = state.cap_counts()
        o_bricks, p_bricks = state.brick_counts()
        return EpisodeResult(
            winner=self.game.winner(state),
            termination_reason=reason,
            final_state=state,
            total_plies=state.ply,
            orange_max_height=state.max_height(Player.ORANGE),
            pink_max_height=state.max_height(Player.PINK),
            orange_caps=o_caps,
            pink_caps=p_caps,
            orange_bricks=o_bricks,
            pink_bricks=p_bricks,
            history=list(self.history),
            seed=seed,
        )
