"""Abstract Game interface following AIMA (Russell & Norvig) conventions.

Search algorithms (Minimax, Alpha-Beta) depend ONLY on this abstract interface
and contain zero game-specific rules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Optional, Sequence, TypeVar

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT")
PlayerT = TypeVar("PlayerT")


class Game(ABC, Generic[StateT, ActionT, PlayerT]):
    """Abstract base class for two-player deterministic turn-based games."""

    @abstractmethod
    def initial_state(self, seed: Optional[int] = None) -> StateT:
        """Return the starting state of a new game."""

    @abstractmethod
    def to_move(self, state: StateT) -> PlayerT:
        """Return the player whose turn it is to move in ``state``."""

    @abstractmethod
    def actions(self, state: StateT) -> Sequence[ActionT]:
        """Return the legal actions available to ``to_move(state)``."""

    @abstractmethod
    def result(self, state: StateT, action: ActionT) -> StateT:
        """Return the successor state obtained by applying ``action`` to ``state``."""

    @abstractmethod
    def is_terminal(self, state: StateT) -> bool:
        """Return True if ``state`` is a terminal (game-over) state."""

    @abstractmethod
    def utility(self, state: StateT, player: PlayerT) -> float:
        """Return the utility of terminal ``state`` from ``player``'s perspective."""

    def winner(self, state: StateT) -> Optional[PlayerT]:
        """Return the winning player in a terminal state, or None for a draw."""
        return None

    def render(self, state: StateT) -> str:
        """Return a human-readable string representation of ``state``."""
        return repr(state)
