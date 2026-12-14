"""Reusable data splitting, preprocessing, modelling, and evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_dataset(
    data: pd.DataFrame,
    target_column: str,
    task: str,
    test_size: float,
    random_seed: int,
    time_column: str | None = None,
    strata_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible train/test split with optional time or strata control."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if target_column not in data.columns:
        raise ValueError(f"Target column not found: {target_column}")

    cleaned = data.dropna(subset=[target_column]).copy()
    if time_column and time_column in cleaned.columns:
        cleaned[time_column] = pd.to_datetime(cleaned[time_column], errors="coerce")
        cleaned = cleaned.sort_values(time_column, kind="stable")
        test_count = max(1, int(round(len(cleaned) * test_size)))
        return cleaned.iloc[:-test_count].copy(), cleaned.iloc[-test_count:].copy()

    stratify = None
    if strata_column and strata_column in cleaned.columns:
        counts = cleaned[strata_column].astype(str).value_counts()
        if len(counts) > 1 and int(counts.min()) >= 2:
            stratify = cleaned[strata_column].astype(str)

    train, test = train_test_split(
        cleaned,
        test_size=test_size,
        random_state=random_seed,
        shuffle=True,
        stratify=stratify,
    )
    return train.copy(), test.copy()


def build_preprocessor(
    feature_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Build imputation, scaling, and one-hot encoding for tabular features."""
    categorical = [column for column in categorical_columns if column in feature_columns]
    numeric = [column for column in feature_columns if column not in categorical]
    transformers = []

    if numeric:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))

    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))

    if not transformers:
        raise ValueError("At least one feature column is required.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_model_pipeline(
    preprocessor: ColumnTransformer,
    model_name: str,
    task: str,
    settings: dict[str, Any] | None = None,
) -> Pipeline:
    """Create a baseline or candidate pipeline with the same preprocessing contract."""
    settings = settings or {}
    if task == "regression":
        if model_name == "baseline":
            estimator = Ridge(alpha=float(settings.get("ridge_alpha", 1.0)))
        elif model_name == "candidate":
            estimator = HistGradientBoostingRegressor(
                max_iter=int(settings.get("hist_max_iter", 300)),
                max_leaf_nodes=int(settings.get("hist_max_leaf_nodes", 31)),
                learning_rate=float(settings.get("hist_learning_rate", 0.06)),
                random_state=int(settings.get("random_seed", 42)),
            )
        else:
            raise ValueError(f"Unsupported regressor: {model_name}")
    elif task == "classification":
        if model_name == "baseline":
            estimator = LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=int(settings.get("random_seed", 42)),
            )
        elif model_name == "candidate":
            estimator = HistGradientBoostingClassifier(
                max_iter=int(settings.get("hist_max_iter", 300)),
                max_leaf_nodes=int(settings.get("hist_max_leaf_nodes", 31)),
                learning_rate=float(settings.get("hist_learning_rate", 0.06)),
                random_state=int(settings.get("random_seed", 42)),
            )
        else:
            raise ValueError(f"Unsupported classifier: {model_name}")
    else:
        raise ValueError("task must be 'classification' or 'regression'.")

    return Pipeline(
        [
            ("preprocess", clone(preprocessor)),
            ("model", estimator),
        ]
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
) -> dict[str, Any]:
    """Calculate transparent primary and secondary evaluation metrics."""
    y_true_array = np.asarray(y_true)
    y_pred_array = np.asarray(y_pred)
    if task == "regression":
        actual = y_true_array.astype(float)
        predicted = y_pred_array.astype(float)
        residual = actual - predicted
        nonzero = np.abs(actual) > 1e-12
        mape = (
            float(np.mean(np.abs(residual[nonzero] / actual[nonzero])) * 100.0)
            if np.any(nonzero)
            else float("nan")
        )
        return {
            "mape_percent": mape,
            "median_ape_percent": (
                float(np.median(np.abs(residual[nonzero] / actual[nonzero])) * 100.0)
                if np.any(nonzero)
                else float("nan")
            ),
            "rmse": float(root_mean_squared_error(actual, predicted)),
            "mae": float(mean_absolute_error(actual, predicted)),
            "r2": float(r2_score(actual, predicted)),
            "within_10_percent": (
                float(
                    np.mean(
                        np.abs(residual[nonzero] / actual[nonzero]) <= 0.10
                    )
                    * 100.0
                )
                if np.any(nonzero)
                else float("nan")
            ),
            "within_15_percent": (
                float(
                    np.mean(
                        np.abs(residual[nonzero] / actual[nonzero]) <= 0.15
                    )
                    * 100.0
                )
                if np.any(nonzero)
                else float("nan")
            ),
        }

    labels = np.unique(np.concatenate([y_true_array, y_pred_array]))
    return {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true_array, y_pred_array)
        ),
        "macro_f1": float(
            f1_score(y_true_array, y_pred_array, average="macro", zero_division=0)
        ),
        "labels": labels.tolist(),
        "confusion_matrix": confusion_matrix(
            y_true_array,
            y_pred_array,
            labels=labels,
        ).tolist(),
    }


def evaluate_by_group(
    groups: pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
) -> dict[str, dict[str, Any]]:
    """Calculate the same evaluation metrics separately for each group."""
    frame = pd.DataFrame(
        {
            "group": groups.astype(str).to_numpy(),
            "actual": np.asarray(y_true),
            "prediction": np.asarray(y_pred),
        }
    )
    output: dict[str, dict[str, Any]] = {}
    for group_name, group_frame in frame.groupby("group", sort=True):
        metrics = evaluate_predictions(
            group_frame["actual"].to_numpy(),
            group_frame["prediction"].to_numpy(),
            task,
        )
        output[str(group_name)] = {
            "count": int(len(group_frame)),
            **{
                key: value
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            },
        }
    return output


def calculate_permutation_importance(
    fitted_pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_columns: list[str],
    task: str,
    n_repeats: int,
    random_seed: int,
) -> list[dict[str, Any]]:
    """Measure how much each original input feature affects held-out performance."""
    scoring = (
        "neg_mean_absolute_error"
        if task == "regression"
        else "neg_f1_macro"
    )
    result = permutation_importance(
        fitted_pipeline,
        x_test[feature_columns],
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_seed,
        n_jobs=1,
    )
    rows = [
        {
            "feature": feature,
            "importance_mean": float(mean),
            "importance_std": float(std),
        }
        for feature, mean, std in zip(
            feature_columns,
            result.importances_mean,
            result.importances_std,
        )
    ]
    return sorted(rows, key=lambda row: row["importance_mean"], reverse=True)

