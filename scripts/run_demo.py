"""Top-level launcher for the mandatory Metrason demo (GUI or CLI)."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ui.cli_demo import run_cli_demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Metrason AI Demo Launcher")
    parser.add_argument("--ui", choices=["gui", "cli"], default="gui", help="Launch desktop GUI or terminal CLI")
    parser.add_argument(
        "--mode",
        choices=["human-vs-ab", "ab-vs-random", "ab-vs-greedy", "ab-vs-ab"],
        default="ab-vs-greedy",
        help="Match mode (CLI)",
    )
    parser.add_argument("--ruleset", choices=["original", "proposed"], default="proposed")
    parser.add_argument("--base-size", type=int, default=15)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--ai", choices=["ab-heuristic", "ab-ml", "greedy", "random"], default="ab-heuristic")
    parser.add_argument("--model", default="models/ridge_eval.joblib")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds between CLI turns")
    args = parser.parse_args()

    if args.ui == "gui":
        from src.ui.gui_app import run_gui

        run_gui()
    else:
        run_cli_demo(
            mode=args.mode,
            ruleset=args.ruleset,
            base_size=args.base_size,
            depth=args.depth,
            ai_type=args.ai,
            seed=args.seed,
            delay=args.delay,
            model_path=args.model,
        )


if __name__ == "__main__":
    main()
