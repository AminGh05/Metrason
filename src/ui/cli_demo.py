"""Interactive CLI demo for Metrason (Alpha-Beta vs Human / Random / Greedy)."""

from __future__ import annotations

import os
import time
from typing import Optional

from src.agents.heuristics import heuristic_eval
from src.agents.players import AlphaBetaAgent, GreedyAgent, HumanAgent, RandomAgent
from src.env.environment import MetrasonEnv
from src.game.metrason import MetrasonConfig, MetrasonGame, Player
from src.ml.evaluator import MLEvaluator


def _build_ai_agent(
    kind: str,
    name: str,
    depth: int,
    seed: Optional[int],
    model_path: str,
):
    if kind == "random":
        return RandomAgent(name=name, seed=seed)
    if kind == "greedy":
        return GreedyAgent(name=name, seed=seed)
    if kind == "ab-ml":
        if os.path.exists(model_path):
            return AlphaBetaAgent(name=name, max_depth=depth, eval_fn=MLEvaluator(model_path))
        print(f"[warn] Model {model_path!r} not found; falling back to heuristic_eval.")
    return AlphaBetaAgent(name=name, max_depth=depth, eval_fn=heuristic_eval)


def run_cli_demo(
    mode: str = "ab-vs-greedy",
    ruleset: str = "proposed",
    base_size: int = 15,
    depth: int = 2,
    ai_type: str = "ab-heuristic",
    seed: Optional[int] = None,
    delay: float = 0.0,
    model_path: str = "models/ridge_eval.joblib",
) -> None:
    """Run an interactive or watched Metrason game in the terminal."""
    cfg = (
        MetrasonConfig.proposed(base_size=base_size)
        if ruleset == "proposed"
        else MetrasonConfig.original(base_size=base_size)
    )
    game = MetrasonGame(cfg)
    env = MetrasonEnv(game)

    if mode == "human-vs-ab":
        agents = {
            Player.ORANGE: HumanAgent("Human (Orange)"),
            Player.PINK: _build_ai_agent(ai_type, f"AI-Pink({ai_type}, d={depth})", depth, seed, model_path),
        }
    elif mode == "ab-vs-random":
        agents = {
            Player.ORANGE: _build_ai_agent(ai_type, f"AlphaBeta(d={depth})", depth, seed, model_path),
            Player.PINK: RandomAgent("Random", seed=(seed + 7) if seed is not None else None),
        }
    elif mode == "ab-vs-greedy":
        agents = {
            Player.ORANGE: _build_ai_agent(ai_type, f"AlphaBeta(d={depth})", depth, seed, model_path),
            Player.PINK: GreedyAgent("Greedy", seed=(seed + 7) if seed is not None else None),
        }
    elif mode == "ab-vs-ab":
        agents = {
            Player.ORANGE: _build_ai_agent("ab-heuristic", f"AB-Heuristic(d={depth})", depth, seed, model_path),
            Player.PINK: _build_ai_agent("ab-ml", f"AB-ML(d={depth})", depth, seed, model_path),
        }
    else:
        raise ValueError(f"Unsupported demo mode: {mode}")

    state = env.reset(seed=seed)
    print("=" * 72)
    print(f"METRASON CLI DEMO | mode={mode} | ruleset={ruleset} | base={base_size} | start={state.to_move.label}")
    print("=" * 72)
    print(game.render(state))

    while not env.is_done():
        player = env.current_player()
        agent = agents[player]
        t0 = time.perf_counter()
        action = agent.select_action(game, state)
        ms = (time.perf_counter() - t0) * 1000.0
        stats = getattr(agent, "last_stats", {})

        state, done, info = env.step(action, decision_time_ms=ms, agent_stats=stats)
        extra = ""
        if "nodes_expanded" in stats:
            extra = (
                f" | val={stats.get('value', 0.0):+.3f}"
                f" nodes={stats['nodes_expanded']}"
                f" pruned={stats.get('nodes_pruned', 0)}"
            )
        print(f"\n--> [{agent.name}] played {action} ({ms:.1f} ms){extra}")
        print(game.render(state))
        if done:
            break
        if delay > 0:
            time.sleep(delay)

    w = game.winner(state)
    reason = game.termination_reason(state)
    print("\n" + "=" * 72)
    if w is None:
        print(f"GAME OVER: DRAW! (reason: {reason}, plies: {state.ply})")
    else:
        print(f"GAME OVER: {w.label} ({agents[w].name}) WINS! (reason: {reason}, plies: {state.ply})")
    print(
        f"Final Height -> Orange: {state.max_height(Player.ORANGE)}, Pink: {state.max_height(Player.PINK)} | "
        f"Caps -> Orange: {state.cap_counts()[0]}, Pink: {state.cap_counts()[1]}"
    )
    print("=" * 72)
