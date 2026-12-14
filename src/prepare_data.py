"""Clean and validate the configured coursework dataset."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from common import load_config, resolve_path, write_json


def normalize_column_name(column: str) -> str:
    """Convert a raw column name to a stable snake_case identifier."""
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", column.strip().lower())
    return normalized.strip("_") or "unnamed_column"


def prepare_dataset(config_path: str) -> Path:
    """Apply defensible baseline cleaning and save a prepared CSV file."""
    config = load_config(config_path)
    input_path = resolve_path(config["input_csv"])
    output_path = resolve_path(config["prepared_csv"])
    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    data = pd.read_csv(input_path)
    original_rows = len(data)
    data.columns = [normalize_column_name(str(column)) for column in data.columns]
    target = normalize_column_name(config["target_column"])
    if target not in data.columns:
        raise ValueError(
            f"Target column '{target}' is missing after normalization. "
            f"Available columns: {data.columns.tolist()}"
        )

    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()
    missing_target_count = int(data[target].isna().sum())
    data = data.dropna(subset=[target]).copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)

    summary = {
        "input_path": config["input_csv"],
        "output_path": config["prepared_csv"],
        "original_rows": original_rows,
        "duplicate_rows_removed": duplicate_count,
        "missing_target_rows_removed": missing_target_count,
        "final_rows": len(data),
        "column_names": data.columns.tolist(),
        "target_column": target,
        "missing_values": {
            column: int(value)
            for column, value in data.isna().sum().items()
            if int(value) > 0
        },
    }
    write_json(summary, "outputs/results/prepare_summary.json")
    print(f"Prepared dataset: {output_path}")
    print(f"Rows: {original_rows} -> {len(data)}")
    return output_path


def main() -> None:
    """Parse command-line arguments and prepare the dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/demo.json",
        help="Path to the JSON project configuration.",
    )
    args = parser.parse_args()
    prepare_dataset(args.config)


if __name__ == "__main__":
    main()

