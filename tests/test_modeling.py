"""Smoke tests for the NumPy modelling utilities."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from modeling import (  # noqa: E402
    WeightedKNNModel,
    evaluate_predictions,
    split_dataset,
)


class ModelingSmokeTests(unittest.TestCase):
    """Verify the most important reproducibility and metric paths."""

    def test_weighted_knn_classification(self) -> None:
        """Nearest neighbours should recover two well-separated classes."""
        x = pd.DataFrame({"feature": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2]})
        y = np.asarray(["low", "low", "low", "high", "high", "high"])
        model = WeightedKNNModel("classification", n_neighbors=1).fit(x, y)
        predictions = model.predict(pd.DataFrame({"feature": [0.05, 10.05]}))
        self.assertEqual(predictions.tolist(), ["low", "high"])

    def test_classification_metrics(self) -> None:
        """Perfect predictions should receive perfect metric values."""
        metrics = evaluate_predictions(
            np.asarray(["a", "b", "b"]),
            np.asarray(["a", "b", "b"]),
            "classification",
        )
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)

    def test_chronological_split(self) -> None:
        """The final observations belong to the test set in time order."""
        data = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=10, freq="h"),
                "target": np.arange(10),
            }
        )
        train, test = split_dataset(
            data,
            target_column="target",
            task="regression",
            test_size=0.2,
            random_seed=42,
            time_column="timestamp",
        )
        self.assertEqual(len(test), 2)
        self.assertEqual(test["target"].tolist(), [8, 9])
        self.assertEqual(train["target"].max(), 7)


if __name__ == "__main__":
    unittest.main()

