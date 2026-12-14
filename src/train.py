"""Train baseline and candidate models and save an auditable evidence package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import input_file_from_config, load_config, resolve_path, write_json
from modeling import (
    build_preprocessor,
    calculate_permutation_importance,
    evaluate_by_group,
    evaluate_predictions,
    make_model_pipeline,
    split_dataset,
)
from prepare_data import normalize_column_name, prepare_dataset


def save_regression_plots(
    test_frame: pd.DataFrame,
    target_column: str,
    predictions: dict[str, np.ndarray],
    candidate_metrics: dict,
    group_metrics: dict,
    importance: list[dict],
) -> list[str]:
    """Save parity, group-error, and feature-importance diagnostics."""
    figure_directory = resolve_path("outputs/figures")
    figure_directory.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    actual = test_frame[target_column].to_numpy(dtype=float)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for axis, model_name, title in (
        (axes[0], "baseline", "Ridge baseline"),
        (axes[1], "candidate", "Gradient-boosting candidate"),
    ):
        predicted = predictions[model_name].astype(float)
        axis.scatter(actual, predicted, s=9, alpha=0.3)
        lower = min(float(actual.min()), float(predicted.min()))
        upper = max(float(actual.max()), float(predicted.max()))
        axis.plot([lower, upper], [lower, upper], linestyle="--", color="black")
        axis.set_title(title)
        axis.set_xlabel("Actual heat transfer coefficient [W/(m² K)]")
        axis.set_ylabel("Predicted heat transfer coefficient [W/(m² K)]")
        axis.grid(alpha=0.2)
    figure.suptitle(
        f"Held-out prediction performance (candidate MAPE: "
        f"{candidate_metrics['mape_percent']:.2f}%)"
    )
    figure.tight_layout()
    parity_path = figure_directory / "parity_baseline_vs_candidate.png"
    figure.savefig(parity_path, dpi=180)
    plt.close(figure)
    saved.append(str(parity_path))

    group_names = sorted(
        group_metrics,
        key=lambda name: group_metrics[name].get("mape_percent", float("nan")),
        reverse=True,
    )
    mape_values = [group_metrics[name]["mape_percent"] for name in group_names]
    figure, axis = plt.subplots(figsize=(9, 6))
    axis.barh(group_names, mape_values)
    axis.set_xlabel("MAPE (%)")
    axis.set_title("Candidate-model error by refrigerant")
    axis.invert_yaxis()
    figure.tight_layout()
    group_path = figure_directory / "mape_by_refrigerant.png"
    figure.savefig(group_path, dpi=180)
    plt.close(figure)
    saved.append(str(group_path))

    ranked = list(reversed(importance))
    features = [item["feature"] for item in ranked]
    values = [item["importance_mean"] for item in ranked]
    errors = [item["importance_std"] for item in ranked]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(features, values, xerr=errors, alpha=0.85)
    axis.set_xlabel("Increase in held-out MAE after permutation")
    axis.set_title("Permutation feature importance")
    figure.tight_layout()
    importance_path = figure_directory / "permutation_importance.png"
    figure.savefig(importance_path, dpi=180)
    plt.close(figure)
    saved.append(str(importance_path))
    return saved


def save_classification_plots(
    metrics: dict[str, dict],
) -> list[str]:
    """Save confusion matrices for classification smoke tests."""
    figure_directory = resolve_path("outputs/figures")
    figure_directory.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    saved = []
    for axis, model_name in zip(axes, ("baseline", "candidate")):
        metric = metrics[model_name]
        matrix = np.asarray(metric["confusion_matrix"])
        total = max(int(matrix.sum()), 1)
        normalized = matrix / total
        labels = metric["labels"]
        image = axis.imshow(normalized, cmap="Blues")
        axis.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels=labels)
        axis.set_title(f"{model_name.title()} confusion matrix")
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        figure.colorbar(image, ax=axis)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    f"{matrix[row, column]}\n{normalized[row, column]:.1%}",
                    ha="center",
                    va="center",
                    color="white" if normalized[row, column] > 0.5 else "black",
                )
    figure.tight_layout()
    output_path = figure_directory / "confusion_matrices.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    saved.append(str(output_path))
    return saved


def train_models(config_path: str) -> dict:
    """Run a reproducible baseline-versus-candidate experiment."""
    config = load_config(config_path)
    prepared_path = resolve_path(config["prepared_csv"])
    if not prepared_path.exists():
        print("Prepared dataset not found; running data preparation first.")
        prepare_dataset(config_path)

    data = pd.read_csv(prepared_path)
    target = normalize_column_name(config["target_column"])
    task = config["task"]
    drop_columns = [
        normalize_column_name(column)
        for column in config.get("drop_columns", [])
    ]
    feature_columns = [
        normalize_column_name(column)
        for column in config.get("feature_columns", [])
    ]
    if not feature_columns:
        feature_columns = [
            column
            for column in data.columns
            if column != target and column not in drop_columns
        ]
    feature_columns = [column for column in feature_columns if column not in drop_columns]
    missing_features = set(feature_columns).difference(data.columns)
    if missing_features:
        raise ValueError(f"Missing feature columns: {sorted(missing_features)}")

    categorical_columns = [
        normalize_column_name(column)
        for column in config.get("categorical_columns", [])
    ]
    strata_column = (
        normalize_column_name(config["strata_column"])
        if config.get("strata_column")
        else None
    )
    source_column = (
        normalize_column_name(config["source_sheet_column"])
        if config.get("source_sheet_column")
        else None
    )

    train_frame, test_frame = split_dataset(
        data=data,
        target_column=target,
        task=task,
        test_size=float(config.get("test_size", 0.25)),
        random_seed=int(config.get("random_seed", 42)),
        time_column=config.get("time_column"),
        strata_column=strata_column,
    )

    preprocessor = build_preprocessor(feature_columns, categorical_columns)
    baseline = make_model_pipeline(
        preprocessor,
        "baseline",
        task,
        settings=config,
    )
    candidate = make_model_pipeline(
        preprocessor,
        "candidate",
        task,
        settings=config,
    )

    x_train = train_frame[feature_columns]
    y_train = train_frame[target].to_numpy()
    x_test = test_frame[feature_columns]
    y_test = test_frame[target].to_numpy()

    baseline.fit(x_train, y_train)
    candidate.fit(x_train, y_train)
    predictions = {
        "baseline": baseline.predict(x_test),
        "candidate": candidate.predict(x_test),
    }
    metrics = {
        name: evaluate_predictions(y_test, prediction, task)
        for name, prediction in predictions.items()
    }

    prediction_frame = pd.DataFrame(
        {
            "row_index": test_frame.index.to_numpy(),
            "actual": y_test,
            "baseline_prediction": predictions["baseline"],
            "candidate_prediction": predictions["candidate"],
        }
    )
    if task == "regression":
        actual_float = np.asarray(y_test, dtype=float)
        candidate_float = np.asarray(predictions["candidate"], dtype=float)
        prediction_frame["candidate_residual"] = actual_float - candidate_float
        prediction_frame["candidate_absolute_percentage_error"] = (
            np.abs((actual_float - candidate_float) / actual_float) * 100.0
        )
    for column in (strata_column, source_column):
        if column and column in test_frame.columns:
            prediction_frame[column] = test_frame[column].to_numpy()

    predictions_path = resolve_path("outputs/results/predictions.csv")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(predictions_path, index=False)

    group_metrics: dict[str, dict] = {}
    if task == "regression" and strata_column and strata_column in test_frame.columns:
        group_metrics = evaluate_by_group(
            test_frame[strata_column],
            y_test,
            predictions["candidate"],
            task,
        )
        write_json(group_metrics, "outputs/results/group_metrics.json")

    importance = calculate_permutation_importance(
        fitted_pipeline=candidate,
        x_test=x_test,
        y_test=y_test,
        feature_columns=feature_columns,
        task=task,
        n_repeats=int(config.get("importance_repeats", 5)),
        random_seed=int(config.get("random_seed", 42)),
    )

    metadata = {
        "config_path": str(config_path),
        "input_file": input_file_from_config(config),
        "task": task,
        "target_column": target,
        "feature_columns": feature_columns,
        "categorical_columns": categorical_columns,
        "dropped_columns": drop_columns,
        "train_rows": int(len(train_frame)),
        "test_rows": int(len(test_frame)),
        "test_size": float(config.get("test_size", 0.25)),
        "random_seed": int(config.get("random_seed", 42)),
        "time_column": config.get("time_column"),
        "strata_column": strata_column,
        "source_sheet_column": source_column,
        "baseline_model": "Ridge regression" if task == "regression" else "balanced logistic regression",
        "candidate_model": (
            "histogram gradient-boosting regressor"
            if task == "regression"
            else "histogram gradient-boosting classifier"
        ),
        "primary_metric": "MAPE" if task == "regression" else "macro F1",
    }

    write_json(metrics, "outputs/results/metrics.json")
    write_json(metadata, "outputs/results/model_metadata.json")
    write_json(importance, "outputs/results/permutation_importance.json")

    model_bundle = {
        "baseline": baseline,
        "candidate": candidate,
        "feature_columns": feature_columns,
        "target_column": target,
    }
    model_path = resolve_path("outputs/models/case1_model_bundle.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_path)

    if task == "regression":
        saved_figures = save_regression_plots(
            test_frame=test_frame,
            target_column=target,
            predictions=predictions,
            candidate_metrics=metrics["candidate"],
            group_metrics=group_metrics,
            importance=importance,
        )
    else:
        saved_figures = save_classification_plots(metrics)

    print(f"Metrics: {resolve_path('outputs/results/metrics.json')}")
    print(f"Predictions: {predictions_path}")
    for figure in saved_figures:
        print(f"Figure: {figure}")
    print(
        "Candidate MAPE: "
        f"{metrics['candidate'].get('mape_percent', float('nan')):.2f}%"
    )
    return {"metrics": metrics, "metadata": metadata, "importance": importance}


def main() -> None:
    """Parse command-line arguments and run model training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/case1.json",
        help="Path to the JSON project configuration.",
    )
    args = parser.parse_args()
    train_models(args.config)


if __name__ == "__main__":
    main()

