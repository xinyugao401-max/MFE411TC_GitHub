"""Train a reference baseline and a candidate model, then save evidence artefacts."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from common import load_config, resolve_path, write_json
from modeling import (
    BaselineModel,
    WeightedKNNModel,
    evaluate_predictions,
    prepare_feature_matrices,
    save_diagnostic_plot,
    split_dataset,
)
from prepare_data import normalize_column_name, prepare_dataset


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
    train, test = split_dataset(
        data=data,
        target_column=target,
        task=task,
        test_size=float(config.get("test_size", 0.25)),
        random_seed=int(config.get("random_seed", 42)),
        time_column=config.get("time_column"),
    )

    x_train, y_train, x_test, y_test, preprocessing = prepare_feature_matrices(
        train=train,
        test=test,
        target_column=target,
        drop_columns=config.get("drop_columns", []),
    )

    baseline = BaselineModel(task).fit(x_train, y_train)
    candidate = WeightedKNNModel(
        task=task,
        n_neighbors=int(config.get("k_neighbors", 5)),
    ).fit(x_train, y_train)

    predictions = {
        "baseline": baseline.predict(x_test),
        "candidate": candidate.predict(x_test),
    }
    metrics = {
        "baseline": evaluate_predictions(y_test, predictions["baseline"], task),
        "candidate": evaluate_predictions(y_test, predictions["candidate"], task),
    }

    metadata = {
        "config_path": str(config_path),
        "task": task,
        "target_column": target,
        "train_rows": len(train),
        "test_rows": len(test),
        "random_seed": int(config.get("random_seed", 42)),
        "time_column": config.get("time_column"),
        "test_size": float(config.get("test_size", 0.25)),
        "k_neighbors": int(config.get("k_neighbors", 5)),
        "preprocessing": preprocessing,
        "model_family": "distance-weighted k-nearest neighbours",
        "baseline": "majority class" if task == "classification" else "mean prediction",
    }

    output_frame = pd.DataFrame(
        {
            "actual": y_test,
            "baseline_prediction": predictions["baseline"],
            "candidate_prediction": predictions["candidate"],
        }
    )
    predictions_path = resolve_path("outputs/results/predictions.csv")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(predictions_path, index=False)

    write_json(metrics, "outputs/results/metrics.json")
    write_json(metadata, "outputs/results/model_metadata.json")

    model_path = resolve_path("outputs/models/candidate_model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as stream:
        pickle.dump({"model": candidate, "preprocessing": preprocessing}, stream)

    plot_name = (
        "classification_confusion_matrix.png"
        if task == "classification"
        else "regression_predictions.png"
    )
    plot_path = save_diagnostic_plot(
        y_true=y_test,
        predictions=predictions,
        task=task,
        output_path=f"outputs/figures/{plot_name}",
    )
    if plot_path:
        print(f"Diagnostic figure: {plot_path}")
    else:
        print("Matplotlib is not installed; diagnostic figure generation was skipped.")

    print(f"Metrics written: {resolve_path('outputs/results/metrics.json')}")
    return {"metrics": metrics, "metadata": metadata}


def main() -> None:
    """Parse command-line arguments and run model training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/demo.json",
        help="Path to the JSON project configuration.",
    )
    args = parser.parse_args()
    train_models(args.config)


if __name__ == "__main__":
    main()

