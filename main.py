from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fifa21_ml.data import load_raw_data
from fifa21_ml.features import prepare_model_data
from fifa21_ml.modeling import train_classification_models, train_regression_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the FIFA 21 ML pipeline.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to fifa21_raw_data.csv. If omitted, kagglehub downloads it.",
    )
    parser.add_argument(
        "--save-cleaned",
        type=Path,
        default=None,
        help="Optional path for saving the cleaned dataset as CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    raw = load_raw_data(args.data_path)
    prepared = prepare_model_data(raw)

    print(f"Raw shape: {raw.shape}")
    print(f"Cleaned shape: {prepared.cleaned.shape}")
    print()

    if args.save_cleaned:
        args.save_cleaned.parent.mkdir(parents=True, exist_ok=True)
        prepared.cleaned.to_csv(args.save_cleaned, index=False)
        print(f"Saved cleaned dataset to {args.save_cleaned}")
        print()

    regression_results = train_regression_models(prepared.X, prepared.y_regression)
    classification_results = train_classification_models(prepared.X, prepared.y_classification)

    print("Regression results")
    print(regression_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print()

    print("Classification results")
    print(classification_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
