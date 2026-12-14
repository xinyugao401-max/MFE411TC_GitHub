"""Assess robustness when entire experimental source sheets are held out."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import load_config, resolve_path, write_json
from modeling import (
    build_preprocessor,
    evaluate_by_group,
    evaluate_predictions,
    make_model_pipeline,
)
from prepare_data import normalize_column_name, prepare_dataset


def grouped_source_audit(config_path: str) -> dict:
    """Hold out complete source sheets for refrigerants with multiple studies."""
    config = load_config(config_path)
    prepared_path = resolve_path(config["prepared_csv"])
    if not prepared_path.exists():
        prepare_dataset(config_path)

    data = pd.read_csv(prepared_path)
    target = normalize_column_name(config["target_column"])
    source_column = normalize_column_name(
        config.get("source_sheet_column", "source_sheet")
    )
    strata_column = normalize_column_name(
        config.get("strata_column", "refrigerant")
    )
    feature_columns = [
        normalize_column_name(column)
        for column in config.get("feature_columns", [])
    ]
    drop_columns = {
        normalize_column_name(column)
        for column in config.get("drop_columns", [])
    }
    feature_columns = [
        column for column in feature_columns if column not in drop_columns
    ]
    categorical_columns = [
        normalize_column_name(column)
        for column in config.get("categorical_columns", [])
    ]

    source_refrigerants = (
        data[[source_column, strata_column]]
        .drop_duplicates()
        .groupby(strata_column)[source_column]
        .nunique()
    )
    eligible_refrigerants = source_refrigerants[source_refrigerants >= 2].index
    eligible = data[data[strata_column].isin(eligible_refrigerants)].copy()
    rng = np.random.default_rng(int(config.get("random_seed", 42)))

    # Hold out source sheets for every refrigerant with at least two sources so
    # the robustness audit is representative instead of landing on only 2-3 fluids.
    test_sources: list[str] = []
    for refrigerant in sorted(eligible_refrigerants.tolist()):
        refrigerant_data = eligible[eligible[strata_column] == refrigerant]
        source_counts = refrigerant_data[source_column].value_counts()
        candidate_sources = source_counts.index.tolist()
        rng.shuffle(candidate_sources)
        target_rows = max(
            1,
            int(round(len(refrigerant_data) * float(config.get("test_size", 0.2)))),
        )
        selected_rows = 0
        for source in candidate_sources:
            test_sources.append(source)
            selected_rows += int(source_counts[source])
            if selected_rows >= target_rows:
                break
    test_sources = sorted(set(test_sources))
    train_data = eligible[~eligible[source_column].isin(test_sources)].copy()
    test_data = eligible[eligible[source_column].isin(test_sources)].copy()

    preprocessor = build_preprocessor(feature_columns, categorical_columns)
    baseline = make_model_pipeline(
        preprocessor,
        "baseline",
        "regression",
        settings=config,
    )
    candidate = make_model_pipeline(
        preprocessor,
        "candidate",
        "regression",
        settings=config,
    )
    baseline.fit(train_data[feature_columns], train_data[target])
    candidate.fit(train_data[feature_columns], train_data[target])
    y_test = test_data[target].to_numpy()
    predictions = {
        "baseline": baseline.predict(test_data[feature_columns]),
        "candidate": candidate.predict(test_data[feature_columns]),
    }
    metrics = {
        name: evaluate_predictions(y_test, values, "regression")
        for name, values in predictions.items()
    }
    group_metrics = evaluate_by_group(
        test_data[strata_column],
        y_test,
        predictions["candidate"],
        "regression",
    )
    output = {
        "design": "unseen experimental-source split",
        "eligible_refrigerants": sorted(eligible_refrigerants.tolist()),
        "test_sources": test_sources,
        "train_rows": int(len(train_data)),
        "test_rows": int(len(test_data)),
        "test_refrigerants": sorted(test_data[strata_column].unique().tolist()),
        "metrics": metrics,
        "candidate_by_refrigerant": group_metrics,
    }
    write_json(output, "outputs/results/source_group_audit.json")

    predictions_frame = pd.DataFrame(
        {
            "source_sheet": test_data[source_column].to_numpy(),
            "refrigerant": test_data[strata_column].to_numpy(),
            "actual": y_test,
            "baseline_prediction": predictions["baseline"],
            "candidate_prediction": predictions["candidate"],
        }
    )
    predictions_frame.to_csv(
        resolve_path("outputs/results/source_group_predictions.csv"),
        index=False,
    )
    print(resolve_path("outputs/results/source_group_audit.json"))
    print(
        "Unseen-source candidate MAPE: "
        f"{metrics['candidate']['mape_percent']:.2f}%"
    )
    return output


def main() -> None:
    """Parse arguments and run the grouped-source robustness audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/case1.json")
    args = parser.parse_args()
    grouped_source_audit(args.config)


if __name__ == "__main__":
    main()

