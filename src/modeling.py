"""Reusable splitting, preprocessing, modelling, and evaluation utilities."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from common import resolve_path


def split_dataset(
    data: pd.DataFrame,
    target_column: str,
    task: str,
    test_size: float,
    random_seed: int,
    time_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible random or chronological train/test split."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if target_column not in data.columns:
        raise ValueError(f"Target column not found: {target_column}")

    cleaned = data.dropna(subset=[target_column]).copy()
    if time_column and time_column in cleaned.columns:
        cleaned[time_column] = pd.to_datetime(cleaned[time_column], errors="coerce")
        cleaned = cleaned.sort_values(time_column, kind="stable")
        test_count = max(1, int(round(len(cleaned) * test_size)))
        train = cleaned.iloc[:-test_count].copy()
        test = cleaned.iloc[-test_count:].copy()
        return train, test

    if task == "classification" and cleaned[target_column].nunique() > 1:
        rng = np.random.default_rng(random_seed)
        train_indices: list[int] = []
        test_indices: list[int] = []
        for _, group in cleaned.groupby(target_column, sort=False):
            indices = group.index.to_numpy()
            rng.shuffle(indices)
            group_test_count = max(1, int(round(len(indices) * test_size)))
            if group_test_count >= len(indices):
                group_test_count = len(indices) - 1
            test_indices.extend(indices[:group_test_count].tolist())
            train_indices.extend(indices[group_test_count:].tolist())
        return cleaned.loc[train_indices].copy(), cleaned.loc[test_indices].copy()

    rng = np.random.default_rng(random_seed)
    indices = rng.permutation(len(cleaned))
    test_count = max(1, int(round(len(cleaned) * test_size)))
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    return cleaned.iloc[train_indices].copy(), cleaned.iloc[test_indices].copy()


def prepare_feature_matrices(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    drop_columns: list[str] | None = None,
) -> tuple[
    pd.DataFrame,
    np.ndarray,
    pd.DataFrame,
    np.ndarray,
    dict[str, Any],
]:
    """Impute, encode, and standardize features using training-set statistics."""
    drop_columns = drop_columns or []
    ignored = set(drop_columns) | {target_column}
    feature_columns = [column for column in train.columns if column not in ignored]
    if not feature_columns:
        raise ValueError("No feature columns remain after exclusions.")

    numeric_columns = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(train[column])
    ]
    categorical_columns = [
        column for column in feature_columns if column not in numeric_columns
    ]

    train_features = train[feature_columns].copy()
    test_features = test[feature_columns].copy()

    numeric_medians = {}
    for column in numeric_columns:
        median = train_features[column].median()
        if pd.isna(median):
            median = 0.0
        numeric_medians[column] = float(median)
        train_features[column] = train_features[column].fillna(median)
        test_features[column] = test_features[column].fillna(median)

    for column in categorical_columns:
        train_features[column] = train_features[column].fillna("__missing__").astype(str)
        test_features[column] = test_features[column].fillna("__missing__").astype(str)

    combined_categorical = pd.concat(
        [train_features[categorical_columns], test_features[categorical_columns]],
        ignore_index=True,
    )
    encoded_categorical = pd.get_dummies(
        combined_categorical,
        columns=categorical_columns,
        dtype=float,
    )

    train_encoded = encoded_categorical.iloc[: len(train_features)].reset_index(drop=True)
    test_encoded = encoded_categorical.iloc[len(train_features) :].reset_index(drop=True)
    test_encoded = test_encoded.reindex(columns=train_encoded.columns, fill_value=0.0)

    train_numeric = train_features[numeric_columns].reset_index(drop=True).astype(float)
    test_numeric = test_features[numeric_columns].reset_index(drop=True).astype(float)
    numeric_means = train_numeric.mean()
    numeric_stds = train_numeric.std(ddof=0).replace(0, 1.0).fillna(1.0)
    train_numeric = (train_numeric - numeric_means) / numeric_stds
    test_numeric = (test_numeric - numeric_means) / numeric_stds

    x_train = pd.concat([train_numeric, train_encoded], axis=1)
    x_test = pd.concat([test_numeric, test_encoded], axis=1)
    x_test = x_test.reindex(columns=x_train.columns, fill_value=0.0)

    metadata = {
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_medians": numeric_medians,
        "numeric_means": numeric_means.to_dict(),
        "numeric_stds": numeric_stds.to_dict(),
        "encoded_feature_columns": x_train.columns.tolist(),
    }
    return (
        x_train,
        train[target_column].to_numpy(),
        x_test,
        test[target_column].to_numpy(),
        metadata,
    )


class BaselineModel:
    """Majority-class or mean-value reference model."""

    def __init__(self, task: str):
        self.task = task
        self.value: Any = None

    def fit(self, x_train: pd.DataFrame, y_train: np.ndarray) -> "BaselineModel":
        """Fit the constant reference prediction."""
        del x_train
        if self.task == "classification":
            labels, counts = np.unique(y_train, return_counts=True)
            self.value = labels[np.argmax(counts)]
        else:
            self.value = float(np.mean(y_train.astype(float)))
        return self

    def predict(self, x_test: pd.DataFrame) -> np.ndarray:
        """Return the same reference prediction for every row."""
        return np.repeat(self.value, len(x_test))


class WeightedKNNModel:
    """Small weighted k-nearest-neighbours model implemented with NumPy."""

    def __init__(self, task: str, n_neighbors: int = 5):
        self.task = task
        self.n_neighbors = n_neighbors
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, x_train: pd.DataFrame, y_train: np.ndarray) -> "WeightedKNNModel":
        """Store the training matrix and labels."""
        self.x_train = x_train.to_numpy(dtype=float)
        self.y_train = y_train.copy()
        self.n_neighbors = max(1, min(self.n_neighbors, len(self.x_train)))
        return self

    def predict(self, x_test: pd.DataFrame) -> np.ndarray:
        """Predict with distance-weighted neighbours."""
        if self.x_train is None or self.y_train is None:
            raise RuntimeError("The model must be fitted before prediction.")

        x_test_array = x_test.to_numpy(dtype=float)
        train_squared = np.sum(self.x_train**2, axis=1)
        predictions: list[Any] = []

        for row in x_test_array:
            squared_distances = (
                np.sum(row**2)
                + train_squared
                - 2.0 * self.x_train.dot(row)
            )
            squared_distances = np.maximum(squared_distances, 0.0)
            neighbour_indices = np.argsort(squared_distances)[: self.n_neighbors]
            distances = np.sqrt(squared_distances[neighbour_indices])
            weights = 1.0 / (distances + 1e-9)
            neighbour_labels = self.y_train[neighbour_indices]

            if self.task == "classification":
                classes, inverse = np.unique(neighbour_labels, return_inverse=True)
                class_weights = np.bincount(inverse, weights=weights)
                predictions.append(classes[np.argmax(class_weights)])
            else:
                predictions.append(
                    float(np.average(neighbour_labels.astype(float), weights=weights))
                )
        return np.asarray(predictions)


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
) -> dict[str, Any]:
    """Calculate transparent primary and secondary evaluation metrics."""
    if task == "classification":
        labels = np.unique(np.concatenate([y_true, y_pred]))
        label_to_index = {label: index for index, label in enumerate(labels)}
        confusion = np.zeros((len(labels), len(labels)), dtype=int)
        for actual, predicted in zip(y_true, y_pred):
            confusion[label_to_index[actual], label_to_index[predicted]] += 1

        accuracy = float(np.trace(confusion) / max(confusion.sum(), 1))
        recalls = []
        f1_scores = []
        for index in range(len(labels)):
            true_positive = confusion[index, index]
            actual_count = confusion[index, :].sum()
            predicted_count = confusion[:, index].sum()
            recall = true_positive / actual_count if actual_count else 0.0
            precision = true_positive / predicted_count if predicted_count else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            recalls.append(float(recall))
            f1_scores.append(float(f1))

        return {
            "accuracy": accuracy,
            "balanced_accuracy": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1_scores)),
            "labels": labels.tolist(),
            "confusion_matrix": confusion.tolist(),
        }

    y_true_float = y_true.astype(float)
    y_pred_float = y_pred.astype(float)
    residual = y_true_float - y_pred_float
    mse = float(np.mean(residual**2))
    variance = float(np.sum((y_true_float - np.mean(y_true_float)) ** 2))
    residual_sum = float(np.sum(residual**2))
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(mse)),
        "r2": float(1.0 - residual_sum / variance) if variance else 0.0,
    }


def save_diagnostic_plot(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    task: str,
    output_path: str,
) -> str | None:
    """Save a confusion matrix or prediction plot when Matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    figure, axis = plt.subplots(figsize=(7, 5))
    if task == "classification":
        candidate = predictions["candidate"]
        metrics = evaluate_predictions(y_true, candidate, task)
        confusion = np.asarray(metrics["confusion_matrix"])
        labels = metrics["labels"]
        image = axis.imshow(confusion, cmap="Blues")
        figure.colorbar(image, ax=axis)
        axis.set_xticks(range(len(labels)), labels=labels, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels=labels)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_title("Candidate model confusion matrix")
        for row in range(confusion.shape[0]):
            for column in range(confusion.shape[1]):
                axis.text(column, row, confusion[row, column], ha="center", va="center")
    else:
        axis.scatter(y_true.astype(float), predictions["baseline"].astype(float), alpha=0.55, label="Baseline")
        axis.scatter(y_true.astype(float), predictions["candidate"].astype(float), alpha=0.55, label="Candidate")
        minimum = min(float(np.min(y_true)), float(np.min(predictions["candidate"])))
        maximum = max(float(np.max(y_true)), float(np.max(predictions["candidate"])))
        axis.plot([minimum, maximum], [minimum, maximum], linestyle="--", color="black")
        axis.set_xlabel("Actual value")
        axis.set_ylabel("Predicted value")
        axis.set_title("Prediction comparison")
        axis.legend()

    figure.tight_layout()
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return str(path)

