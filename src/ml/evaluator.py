"""Runtime wrapper plugging a trained scikit-learn model into Alpha-Beta."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.agents.heuristics import extract_features
from src.game.base import Game
from src.game.metrason import MetrasonGame, MetrasonState, Player


class MLEvaluator:
    """Callable evaluation function backed by a trained regression model.

    Returns exact ``game.utility`` on terminal states and clips non-terminal
    predictions strictly inside ``[-0.95, +0.95]`` so proven terminal wins
    (+1.0) and losses (-1.0) always take priority during search.
    """

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self.model = joblib.load(model_path)

        # Fast-path coefficients for StandardScaler + Ridge to avoid per-leaf
        # scikit-learn DataFrame/array validation overhead during tree search.
        self._fast_linear: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None
        if isinstance(self.model, Pipeline):
            scaler = self.model.named_steps.get("scaler")
            ridge = self.model.named_steps.get("ridge")
            if scaler is not None and isinstance(ridge, Ridge):
                self._fast_linear = (
                    scaler.mean_.astype(np.float64),
                    scaler.scale_.astype(np.float64),
                    ridge.coef_.astype(np.float64),
                    float(ridge.intercept_),
                )

    def __call__(self, game: Game, state: MetrasonState, player: Player) -> float:
        assert isinstance(game, MetrasonGame)
        if game.is_terminal(state):
            return game.utility(state, player)

        feats = extract_features(game, state, player)
        if self._fast_linear is not None:
            mean, scale, coef, intercept = self._fast_linear
            x = np.asarray(feats, dtype=np.float64)
            pred = float(np.dot((x - mean) / scale, coef) + intercept)
        else:
            x = np.asarray([feats], dtype=np.float32)
            pred = float(self.model.predict(x)[0])
        return max(-0.95, min(0.95, pred))
