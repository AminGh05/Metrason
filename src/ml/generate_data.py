"""Self-play dataset generator for training Metrason value/eval models.

Generates labeled (feature_vector, game_outcome) pairs using diverse matchups:
  - Random vs Random
  - Random vs Greedy
  - Greedy vs Greedy

Every sampled state is recorded from BOTH players' perspectives for exact
color symmetry, tagged with ``episode_id`` to prevent train/test leakage.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import pandas as pd

from src.agents.heuristics import FEATURE_NAMES, extract_features
from src.agents.players import GreedyAgent, RandomAgent
from src.env.environment import MetrasonEnv
from src.game.metrason import MetrasonConfig, MetrasonGame, Player


class _EpsilonGreedyAgent:
    """Simple noisy greedy agent for richer tactical self-play coverage."""

    def __init__(self, name: str, epsilon: float = 0.25, seed: Optional[int] = None) -> None:
        self.name = name
        self._epsilon = epsilon
        self._rng = random.Random(seed)
        self._rand = RandomAgent(name + "-r", seed=seed)
        self._greedy = GreedyAgent(name + "-g", seed=seed)
        self.last_stats: dict = {}

    def select_action(self, game, state):
        if self._rng.random() < self._epsilon:
            return self._rand.select_action(game, state)
        return self._greedy.select_action(game, state)


def generate_self_play_dataset(
    num_episodes: int = 600,
    base_size: int = 15,
    mode: str = "original",
    sample_every: int = 2,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """Generate a supervised dataset of non-terminal states labeled by final outcome."""
    rng = random.Random(seed)
    rows: list[dict] = []

    matchups = [
        ("rand_vs_rand", 0.25),
        ("rand_vs_greedy", 0.25),
        ("eps_vs_eps", 0.35),
        ("greedy_vs_greedy", 0.15),
    ]
    names = [m[0] for m in matchups]
    weights = [m[1] for m in matchups]

    for ep_idx in range(num_episodes):
        ep_seed = rng.randint(0, 10_000_000)
        # Mix random & symmetric initial caps for generalization across both rulesets
        if mode == "both":
            use_proposed = (ep_idx % 2 == 1)
        else:
            use_proposed = (mode == "proposed")

        cfg = (
            MetrasonConfig.proposed(base_size=base_size)
            if use_proposed
            else MetrasonConfig.original(base_size=base_size)
        )
        game = MetrasonGame(cfg)
        env = MetrasonEnv(game)

        matchup = rng.choices(names, weights=weights, k=1)[0]
        if matchup == "rand_vs_rand":
            agents = {
                Player.ORANGE: RandomAgent("O-R", seed=ep_seed + 1),
                Player.PINK: RandomAgent("P-R", seed=ep_seed + 2),
            }
        elif matchup == "rand_vs_greedy":
            if ep_idx % 2 == 0:
                agents = {
                    Player.ORANGE: RandomAgent("O-R", seed=ep_seed + 1),
                    Player.PINK: GreedyAgent("P-G", seed=ep_seed + 2),
                }
            else:
                agents = {
                    Player.ORANGE: GreedyAgent("O-G", seed=ep_seed + 1),
                    Player.PINK: RandomAgent("P-R", seed=ep_seed + 2),
                }
        elif matchup == "eps_vs_eps":
            agents = {
                Player.ORANGE: _EpsilonGreedyAgent("O-EG", epsilon=0.30, seed=ep_seed + 1),
                Player.PINK: _EpsilonGreedyAgent("P-EG", epsilon=0.30, seed=ep_seed + 2),
            }
        else:
            agents = {
                Player.ORANGE: GreedyAgent("O-G", seed=ep_seed + 1),
                Player.PINK: GreedyAgent("P-G", seed=ep_seed + 2),
            }

        result = env.run_episode(agents, seed=ep_seed)
        final_o = game.utility(result.final_state, Player.ORANGE)
        final_p = -final_o

        h_diff_o = (result.orange_max_height - result.pink_max_height) / float(base_size)
        h_diff_p = -h_diff_o

        # Sample states along the trajectory (skipping terminal state itself)
        sampled_records = [
            rec
            for rec in result.history[:-1]
            if rec.state_after is not None and not game.is_terminal(rec.state_after)
        ]
        if sample_every > 1 and len(sampled_records) > sample_every:
            sampled_records = sampled_records[::sample_every]

        for rec in sampled_records:
            st = rec.state_after
            assert st is not None
            for player, target, h_margin in (
                (Player.ORANGE, final_o, h_diff_o),
                (Player.PINK, final_p, h_diff_p),
            ):
                feats = extract_features(game, st, player)
                row = {
                    "episode_id": ep_idx,
                    "matchup": matchup,
                    "ruleset": "proposed" if use_proposed else "original",
                    "ply": st.ply,
                    "outcome": float(target),
                    "final_height_margin": float(h_margin),
                }
                for fname, fval in zip(FEATURE_NAMES, feats):
                    row[fname] = float(fval)
                rows.append(row)

    df = pd.DataFrame(rows)
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        df.to_csv(save_path, index=False)
    return df
