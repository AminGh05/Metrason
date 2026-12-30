"""Abstract Agent interface completely independent of the simulation Environment."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from src.game.base import Game

StateT = TypeVar("StateT")
ActionT = TypeVar("ActionT")
PlayerT = TypeVar("PlayerT")


class Agent(ABC, Generic[StateT, ActionT, PlayerT]):
    """Abstract decision-making agent.

    Agents depend ONLY on the abstract ``Game`` interface and receive a state
    snapshot—they hold no reference to ``MetrasonEnv``.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.last_stats: dict[str, Any] = {}

    @abstractmethod
    def select_action(
        self,
        game: Game[StateT, ActionT, PlayerT],
        state: StateT,
    ) -> ActionT:
        """Choose and return a legal action for ``game.to_move(state)``."""

    def reset(self) -> None:
        """Optional hook called between episodes."""
        self.last_stats = {}

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
