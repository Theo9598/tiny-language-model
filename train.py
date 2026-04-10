from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import build_experiment_config
from src.train_utils import run_training
from src.utils import ensure_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a TinyStories decoder-only transformer.")
    parser.add_argument("--preset", choices=["small", "base", "large"], default="base")
    parser.add_argument("--train-story-limit", type=int, default=1_000_000)
    parser.add_argument("--max-steps", type=int, default=10_000)
    args = parser.parse_args()

    root_dir = Path(__file__).resolve().parent
    ensure_dir(root_dir / "data")
    ensure_dir(root_dir / "artifacts")
    ensure_dir(root_dir / "reports")
    ensure_dir(root_dir / "src")

    config = build_experiment_config(
        preset=args.preset,
        root_dir=root_dir,
        train_story_limit=args.train_story_limit,
        max_steps=args.max_steps,
    )
    summary = run_training(config, root_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
