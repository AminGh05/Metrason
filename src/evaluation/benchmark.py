"""Comprehensive performance evaluation & benchmarking suite for Metrason."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.agents.heuristics import heuristic_eval, metrason_move_order
from src.agents.players import AlphaBetaAgent, GreedyAgent, RandomAgent
from src.agents.search import alpha_beta_search, minimax_search
from src.env.environment import MetrasonEnv
from src.game.base import Game
from src.game.metrason import (
    Action,
    Cap,
    CapStatus,
    MetrasonConfig,
    MetrasonGame,
    MetrasonState,
    Player,
    empty_grid,
)
from src.ml.evaluator import MLEvaluator


class _BenchmarkTicTacToe(Game[tuple[str, ...], int, str]):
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
        return [] if self.is_terminal(state) else [i for i, c in enumerate(state) if c == " "]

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
        return 0.0 if w is None else (1.0 if w == player else -1.0)


def run_pruning_benchmark(results_dir: str = "results") -> pd.DataFrame:
    """Compare exact Minimax vs Alpha-Beta (default & ordered) on solvable states."""
    os.makedirs(results_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # 1. Unrelated Tic-Tac-Toe midgame (3 moves played)
    ttt = _BenchmarkTicTacToe()
    ttt_state = ("X", " ", " ", " ", "O", " ", " ", " ", "X")
    cases: list[tuple[str, Game, Any, Optional[Callable]]] = [
        ("TicTacToe (6 empty)", ttt, ttt_state, None),
    ]

    # 2. Small Metrason boards with non-trivial exact search trees
    g3 = MetrasonGame(MetrasonConfig.original(base_size=3, num_caps=3, starting_player=Player.ORANGE))
    s3_empty = MetrasonState(
        grid=empty_grid(3),
        caps=(
            Cap(0, CapStatus.FREE_INSIDE, row=1, col=0),
            Cap(1, CapStatus.FREE_INSIDE, row=1, col=1),
            Cap(2, CapStatus.FREE_INSIDE, row=2, col=0),
        ),
        to_move=Player.ORANGE,
    )
    cases.append(("Metrason N=3 (empty, 6 slots)", g3, s3_empty, metrason_move_order))

    s3_mid = MetrasonState(
        grid=((0, -1, -1), (-1, -1), (-1,)),
        caps=(
            Cap(0, CapStatus.FREE_INSIDE, row=1, col=0),
            Cap(1, CapStatus.FREE_INSIDE, row=1, col=1),
            Cap(2, CapStatus.FREE_INSIDE, row=2, col=0),
        ),
        to_move=Player.PINK,
    )
    cases.append(("Metrason N=3 (1 placed)", g3, s3_mid, metrason_move_order))

    # 3. Base=4 mid-game (no instant 1-ply win)
    g4 = MetrasonGame(MetrasonConfig.original(base_size=4, num_caps=3, starting_player=Player.ORANGE))
    s4 = MetrasonState(
        grid=((0, 1, -1, 1), (-1, -1, -1), (-1, -1), (-1,)),
        caps=(
            Cap(0, CapStatus.FREE_INSIDE, row=2, col=0),
            Cap(1, CapStatus.FREE_INSIDE, row=2, col=1),
            Cap(2, CapStatus.FREE_INSIDE, row=3, col=0),
        ),
        to_move=Player.ORANGE,
    )
    cases.append(("Metrason N=4 (3 placed)", g4, s4, metrason_move_order))

    for label, game, state, order_fn in cases:
        t0 = time.perf_counter()
        mm = minimax_search(game, state)
        mm_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        ab = alpha_beta_search(game, state, order_fn=None)
        ab_ms = (time.perf_counter() - t0) * 1000.0

        assert mm.value == ab.value, f"Value mismatch on {label}: {mm.value} vs {ab.value}"

        row: dict[str, Any] = {
            "case": label,
            "optimal_value": mm.value,
            "minimax_nodes": mm.nodes_expanded,
            "minimax_ms": round(mm_ms, 3),
            "ab_nodes": ab.nodes_expanded,
            "ab_pruned": ab.nodes_pruned,
            "ab_ms": round(ab_ms, 3),
            "ab_reduction_pct": round(100.0 * (1.0 - ab.nodes_expanded / max(1, mm.nodes_expanded)), 2),
        }
        if order_fn is not None:
            t0 = time.perf_counter()
            abo = alpha_beta_search(game, state, order_fn=order_fn)
            abo_ms = (time.perf_counter() - t0) * 1000.0
            assert mm.value == abo.value
            row["ab_ordered_nodes"] = abo.nodes_expanded
            row["ab_ordered_ms"] = round(abo_ms, 3)
            row["ab_ordered_reduction_pct"] = round(
                100.0 * (1.0 - abo.nodes_expanded / max(1, mm.nodes_expanded)), 2
            )
        else:
            row["ab_ordered_nodes"] = ab.nodes_expanded
            row["ab_ordered_ms"] = round(ab_ms, 3)
            row["ab_ordered_reduction_pct"] = row["ab_reduction_pct"]
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "pruning_benchmark.csv"), index=False)

    # Plot
    x = np.arange(len(df))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(x - w, df["minimax_nodes"], w, label="Minimax (exact)", color="#E76F51")
    ax.bar(x, df["ab_nodes"], w, label="Alpha-Beta", color="#4C78A8")
    ax.bar(x + w, df["ab_ordered_nodes"], w, label="Alpha-Beta + Ordering", color="#2A9D8F")
    ax.set_xticks(x)
    ax.set_xticklabels(df["case"], rotation=15, ha="right")
    ax.set_ylabel("Nodes Expanded (log scale)")
    ax.set_yscale("log")
    ax.set_title("Exact Search Pruning Efficiency: Minimax vs. Alpha-Beta")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "pruning_efficiency.png"), dpi=150)
    plt.close(fig)
    return df


def run_scaling_benchmark(results_dir: str = "results") -> pd.DataFrame:
    """Measure branching factor, nodes expanded, and decision time across base sizes."""
    os.makedirs(results_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []
    sizes = [5, 9, 13, 15, 19]

    for n in sizes:
        game = MetrasonGame(MetrasonConfig.proposed(base_size=n))
        state = game.initial_state(seed=100 + n)
        # Advance 4 greedy plies so pyramid has multiple rows & branching options
        g_agent = GreedyAgent(seed=n)
        for _ in range(min(4, n - 1)):
            if not game.is_terminal(state):
                state = game.result(state, g_agent.select_action(game, state))
        bf = len(game.actions(state))

        for depth in (2, 3):
            agent = AlphaBetaAgent(max_depth=depth, use_move_ordering=True)
            t0 = time.perf_counter()
            agent.select_action(game, state)
            ms = (time.perf_counter() - t0) * 1000.0
            rows.append({
                "base_size": n,
                "total_slots": n * (n + 1) // 2,
                "depth": depth,
                "branching_factor": bf,
                "nodes_expanded": agent.last_stats["nodes_expanded"],
                "nodes_pruned": agent.last_stats["nodes_pruned"],
                "decision_ms": round(ms, 2),
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "scaling_benchmark.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for depth, color in ((2, "#4C78A8"), (3, "#F58518")):
        sub = df[df["depth"] == depth]
        axes[0].plot(sub["base_size"], sub["nodes_expanded"], marker="o", color=color, label=f"Depth {depth}")
        axes[1].plot(sub["base_size"], sub["decision_ms"], marker="o", color=color, label=f"Depth {depth}")
    axes[0].set_xlabel("Pyramid Base Size (N)")
    axes[0].set_ylabel("Nodes Expanded")
    axes[0].set_title("Search Tree Growth vs. Base Size")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Pyramid Base Size (N)")
    axes[1].set_ylabel("Decision Time (ms)")
    axes[1].set_title("Alpha-Beta Decision Latency vs. Base Size")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "scaling_nodes_time.png"), dpi=150)
    plt.close(fig)
    return df


def _play_matchup(
    label: str,
    agent_a_fn: Callable[[int], Any],
    agent_b_fn: Callable[[int], Any],
    games_count: int = 20,
    base_size: int = 15,
    proposed: bool = True,
) -> dict[str, Any]:
    wins_a = 0
    wins_b = 0
    draws = 0
    cap_wins_a = 0
    plies_list: list[int] = []
    h_margins_a: list[float] = []
    times_a: list[float] = []
    nodes_a: list[int] = []

    for i in range(games_count):
        seed = 1000 + i
        cfg = MetrasonConfig.proposed(base_size=base_size) if proposed else MetrasonConfig.original(base_size=base_size)
        game = MetrasonGame(cfg)
        env = MetrasonEnv(game)

        a_player = Player.ORANGE if i % 2 == 0 else Player.PINK
        b_player = a_player.opponent
        agents = {a_player: agent_a_fn(seed), b_player: agent_b_fn(seed + 5000)}
        res = env.run_episode(agents, seed=seed)

        if res.winner is a_player:
            wins_a += 1
            if res.termination_reason in ("all_caps_captured", "double_free_cap"):
                cap_wins_a += 1
        elif res.winner is b_player:
            wins_b += 1
        else:
            draws += 1

        plies_list.append(res.total_plies)
        margin = (
            res.orange_max_height - res.pink_max_height
            if a_player is Player.ORANGE
            else res.pink_max_height - res.orange_max_height
        )
        h_margins_a.append(margin)
        for rec in res.history:
            if rec.player is a_player:
                times_a.append(rec.decision_time_ms)
                if "nodes_expanded" in rec.agent_stats:
                    nodes_a.append(int(rec.agent_stats["nodes_expanded"]))

    return {
        "matchup": label,
        "games": games_count,
        "a_wins": wins_a,
        "b_wins": wins_b,
        "draws": draws,
        "a_win_rate_pct": round(100.0 * wins_a / games_count, 1),
        "draw_rate_pct": round(100.0 * draws / games_count, 1),
        "a_3cap_win_pct": round(100.0 * cap_wins_a / max(1, wins_a), 1),
        "avg_height_margin_a": round(float(np.mean(h_margins_a)), 2),
        "avg_plies": round(float(np.mean(plies_list)), 1),
        "a_avg_ms_per_move": round(float(np.mean(times_a)), 2) if times_a else 0.0,
        "a_avg_nodes": round(float(np.mean(nodes_a)), 1) if nodes_a else 0.0,
    }


def run_tournament(
    results_dir: str = "results",
    models_dir: str = "models",
    games_per_matchup: int = 20,
    base_size: int = 15,
) -> pd.DataFrame:
    """Evaluate agents head-to-head with color-swapped balanced seeds."""
    os.makedirs(results_dir, exist_ok=True)
    ridge_path = os.path.join(models_dir, "ridge_eval.joblib")
    best_path = os.path.join(models_dir, "best_eval_model.joblib")
    mlp_path = os.path.join(models_dir, "mlp_eval.joblib")

    matchups: list[tuple[str, Callable[[int], Any], Callable[[int], Any], int]] = [
        (
            "Greedy vs Random",
            lambda s: GreedyAgent("Greedy", seed=s),
            lambda s: RandomAgent("Random", seed=s),
            games_per_matchup,
        ),
        (
            "AB(d2, Heuristic) vs Random",
            lambda s: AlphaBetaAgent("AB-H", max_depth=2, eval_fn=heuristic_eval),
            lambda s: RandomAgent("Random", seed=s),
            games_per_matchup,
        ),
        (
            "AB(d2, Heuristic) vs Greedy",
            lambda s: AlphaBetaAgent("AB-H", max_depth=2, eval_fn=heuristic_eval),
            lambda s: GreedyAgent("Greedy", seed=s),
            games_per_matchup,
        ),
    ]

    if os.path.exists(ridge_path):
        ridge_eval = MLEvaluator(ridge_path)
        matchups.append((
            "AB(d2, ML-Ridge) vs Random",
            lambda s: AlphaBetaAgent("AB-Ridge", max_depth=2, eval_fn=ridge_eval),
            lambda s: RandomAgent("Random", seed=s),
            games_per_matchup,
        ))
        matchups.append((
            "AB(d2, ML-Ridge) vs Greedy",
            lambda s: AlphaBetaAgent("AB-Ridge", max_depth=2, eval_fn=ridge_eval),
            lambda s: GreedyAgent("Greedy", seed=s),
            games_per_matchup,
        ))
        matchups.append((
            "AB(d2, Heuristic) vs AB(d2, ML-Ridge)",
            lambda s: AlphaBetaAgent("AB-H", max_depth=2, eval_fn=heuristic_eval),
            lambda s: AlphaBetaAgent("AB-Ridge", max_depth=2, eval_fn=ridge_eval),
            min(16, games_per_matchup),
        ))

    if os.path.exists(mlp_path):
        mlp_eval = MLEvaluator(mlp_path)
        matchups.append((
            "AB(d2, ML-MLP) vs Greedy",
            lambda s: AlphaBetaAgent("AB-MLP", max_depth=2, eval_fn=mlp_eval),
            lambda s: GreedyAgent("Greedy", seed=s),
            min(16, games_per_matchup),
        ))
        matchups.append((
            "AB(d2, Heuristic) vs AB(d2, ML-MLP)",
            lambda s: AlphaBetaAgent("AB-H", max_depth=2, eval_fn=heuristic_eval),
            lambda s: AlphaBetaAgent("AB-MLP", max_depth=2, eval_fn=mlp_eval),
            min(12, games_per_matchup),
        ))
    elif os.path.exists(best_path):
        best_eval = MLEvaluator(best_path)
        matchups.append((
            "AB(d2, ML-Best) vs Greedy",
            lambda s: AlphaBetaAgent("AB-ML", max_depth=2, eval_fn=best_eval),
            lambda s: GreedyAgent("Greedy", seed=s),
            min(12, games_per_matchup),
        ))

    rows = [
        _play_matchup(lbl, a_fn, b_fn, games_count=g_cnt, base_size=base_size, proposed=True)
        for lbl, a_fn, b_fn, g_cnt in matchups
    ]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "tournament_results.csv"), index=False)

    # Stacked horizontal win/draw/loss bar chart
    labels = df["matchup"].tolist()[::-1]
    win_p = df["a_win_rate_pct"].tolist()[::-1]
    draw_p = df["draw_rate_pct"].tolist()[::-1]
    loss_p = [round(100.0 - w - d, 1) for w, d in zip(win_p, draw_p)]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.barh(labels, win_p, color="#2A9D8F", label="Player A Win %")
    ax.barh(labels, draw_p, left=win_p, color="#E9C46A", label="Draw %")
    ax.barh(
        labels,
        loss_p,
        left=[w + d for w, d in zip(win_p, draw_p)],
        color="#E76F51",
        label="Player B Win %",
    )
    for i, w in enumerate(win_p):
        if w >= 8:
            ax.text(w / 2, i, f"{w:.0f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage of Games (%)")
    ax.set_title(f"Head-to-Head Tournament Results (N={base_size}, Color-Balanced)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "tournament_winrates.png"), dpi=150)
    plt.close(fig)
    return df


def run_ruleset_comparison(results_dir: str = "results", games_count: int = 100) -> pd.DataFrame:
    """Compare Original vs Proposed rulesets over Greedy-vs-Greedy self-play."""
    os.makedirs(results_dir, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for label, cfg_fn in (
        ("Original (Random Caps, No Tie-Break)", lambda: MetrasonConfig.original(base_size=15)),
        ("Proposed (Symmetric Caps, Tie-Break)", lambda: MetrasonConfig.proposed(base_size=15)),
    ):
        first_wins = 0
        draws = 0
        cap_wins = 0
        plies: list[int] = []
        for i in range(games_count):
            seed = 2000 + i
            game = MetrasonGame(cfg_fn())
            env = MetrasonEnv(game)
            init_st = game.initial_state(seed=seed)
            first_player = init_st.to_move
            agents = {
                Player.ORANGE: GreedyAgent("O-G", seed=seed + 1),
                Player.PINK: GreedyAgent("P-G", seed=seed + 2),
            }
            res = env.run_episode(agents, seed=seed)
            if res.winner is None:
                draws += 1
            elif res.winner is first_player:
                first_wins += 1
            if res.termination_reason in ("all_caps_captured", "double_free_cap"):
                cap_wins += 1
            plies.append(res.total_plies)

        rows.append({
            "ruleset": label,
            "games": games_count,
            "first_player_win_pct": round(100.0 * first_wins / games_count, 1),
            "draw_pct": round(100.0 * draws / games_count, 1),
            "all_caps_end_pct": round(100.0 * cap_wins / games_count, 1),
            "avg_plies": round(float(np.mean(plies)), 1),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "ruleset_comparison.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x = np.arange(3)
    w = 0.34
    metrics_cols = ["first_player_win_pct", "draw_pct", "all_caps_end_pct"]
    labels = ["1st-Player Win %", "Draw Rate %", "3-Cap Ending %"]
    v0 = [df.loc[0, c] for c in metrics_cols]
    v1 = [df.loc[1, c] for c in metrics_cols]
    ax.bar(x - w / 2, v0, w, label="Original Rules", color="#4C78A8")
    ax.bar(x + w / 2, v1, w, label="Proposed Rules", color="#2A9D8F")
    ax.axhline(50, linestyle="--", color="#888888", linewidth=0.9, label="Ideal 50% balance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"Original vs. Proposed Metrason Rules ({games_count} Greedy vs. Greedy Games)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "ruleset_comparison.png"), dpi=150)
    plt.close(fig)
    return df
