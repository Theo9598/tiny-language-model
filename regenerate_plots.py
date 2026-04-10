from __future__ import annotations

import argparse
from pathlib import Path

from src.train_utils import plot_training_curves


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate training-curve plots from metrics logs.")
    parser.add_argument("--preset", choices=["small", "base", "large"], nargs="+", required=True)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    for preset in args.preset:
        log_path = root / "artifacts" / preset / "metrics.jsonl"
        out_path = root / "reports" / preset / "training_curve.png"
        plot_training_curves(log_path, out_path)
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
