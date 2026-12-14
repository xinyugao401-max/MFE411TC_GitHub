"""Smoke tests for splitting, metrics, and the modelling pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from modeling import (  # noqa: E402
    build_preprocessor,
    evaluate_predictions,
    make_model_pipeline,
    split_dataset,
)


class ModelingSmokeTests(unittest.TestCase):
    """Verify core metric, split, and fitting behavior."""

    def test_regression_metrics(self) -> None:
        """Perfect predictions should receive ideal regression metrics."""
        metrics = evaluate_predictions(
            np.asarray([10.0, 20.0, 30.0]),
            np.asarray([10.0, 20.0, 30.0]),
            "regression",
        )
        self.assertAlmostEqual(metrics["mape_percent"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["r2"], 1.0)

    def test_stratified_split(self) -> None:
        """Refrigerant groups should remain represented in train and test."""
        data = pd.DataFrame(
            {
                "refrigerant": ["A"] * 10 + ["B"] * 10,
                "target": np.arange(20, dtype=float),
            }
        )
        train, test = split_dataset(
            data,
            target_column="target",
            task="regression",
            test_size=0.2,
            random_seed=42,
            strata_column="refrigerant",
        )
        self.assertEqual(set(train["refrigerant"]), {"A", "B"})
        self.assertEqual(set(test["refrigerant"]), {"A", "B"})
        self.assertEqual(len(test), 4)

    def test_regression_pipeline_smoke(self) -> None:
        """The configured regressors should fit a small mixed-type dataset."""
        rng = np.random.default_rng(42)
        row_count = 60
        data = pd.DataFrame(
            {
                "refrigerant": rng.choice(["A", "B"], row_count),
                "temperature": rng.normal(20, 3, row_count),
                "heat_flux": rng.uniform(5, 30, row_count),
            }
        )
        data["target"] = (
            100.0
            + 3.0 * data["temperature"]
            + 1.5 * data["heat_flux"]
            + np.where(data["refrigerant"] == "A", 10.0, -5.0)
        )
        features = ["refrigerant", "temperature", "heat_flux"]
        preprocessor = build_preprocessor(features, ["refrigerant"])
        pipeline = make_model_pipeline(
            preprocessor,
            "candidate",
            "regression",
            settings={"hist_max_iter": 20, "random_seed": 42},
        )
        pipeline.fit(data[features], data["target"])
        predictions = pipeline.predict(data[features].head(5))
        self.assertEqual(len(predictions), 5)
        self.assertTrue(np.isfinite(predictions).all())


if __name__ == "__main__":
    unittest.main()

