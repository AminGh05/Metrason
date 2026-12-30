"""Run all Metrason evaluation benchmarks and export CSV tables + PNG charts."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evaluation.benchmark import (
    run_pruning_benchmark,
    run_ruleset_comparison,
    run_scaling_benchmark,
    run_tournament,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Metrason performance evaluation suite.")
    parser.add_argument("--games", type=int, default=20, help="Games per tournament matchup")
    parser.add_argument("--ruleset-games", type=int, default=100, help="Games per ruleset comparison")
    parser.add_argument("--base-size", type=int, default=15)
    args = parser.parse_args()

    print("[1/4] Exact Minimax vs. Alpha-Beta pruning benchmark...")
    df_prune = run_pruning_benchmark("results")
    print(df_prune.to_string(index=False))

    print("\n[2/4] Scaling & latency benchmark across base sizes...")
    df_scale = run_scaling_benchmark("results")
    print(df_scale.to_string(index=False))

    print(f"\n[3/4] Head-to-head agent tournament (base={args.base_size})...")
    df_tourn = run_tournament("results", "models", games_per_matchup=args.games, base_size=args.base_size)
    print(df_tourn.to_string(index=False))

    print(f"\n[4/4] Original vs. Proposed ruleset comparison ({args.ruleset_games} games each)...")
    df_rules = run_ruleset_comparison("results", games_count=args.ruleset_games)
    print(df_rules.to_string(index=False))

    print("\nAll benchmark CSVs and PNG plots saved under results/.")


if __name__ == "__main__":
    main()
