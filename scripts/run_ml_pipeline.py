"""CLI script to generate self-play data and train Metrason ML evaluators."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ml.generate_data import generate_self_play_dataset
from src.ml.train_eval import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Metrason self-play data & train eval models.")
    parser.add_argument("--episodes", type=int, default=600, help="Number of self-play episodes")
    parser.add_argument("--base-size", type=int, default=15, help="Pyramid base size")
    parser.add_argument("--mode", choices=["original", "proposed", "both"], default="both")
    parser.add_argument("--sample-every", type=int, default=2, help="Sample 1 state every N plies")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[1/2] Generating {args.episodes} self-play episodes (base={args.base_size}, mode={args.mode})...")
    df = generate_self_play_dataset(
        num_episodes=args.episodes,
        base_size=args.base_size,
        mode=args.mode,
        sample_every=args.sample_every,
        seed=args.seed,
        save_path="data/self_play_dataset.csv",
    )
    print(f"      Generated {len(df):,} state-perspective rows across {df['episode_id'].nunique()} episodes.")

    print("[2/2] Training Ridge, RandomForest, HistGBR, and MLP models...")
    summary = train_and_evaluate(df, models_dir="models", results_dir="results", random_state=args.seed)
    print("\n=== ML Evaluation Summary ===")
    print(json.dumps(summary["models"], indent=2))
    print(f"Best model by RMSE: {summary['best_model']} -> saved to models/best_eval_model.joblib")


if __name__ == "__main__":
    main()
