"""Create a readable Markdown summary from stored experiment metrics."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import load_config, resolve_path, write_json


def read_json(path: str) -> dict | list:
    """Load a JSON artefact from a repository-relative path."""
    with resolve_path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def evaluate_summary(config_path: str) -> str:
    """Write a compact baseline-versus-candidate comparison."""
    load_config(config_path)
    metrics = read_json("outputs/results/metrics.json")
    metadata = read_json("outputs/results/model_metadata.json")
    importance = read_json("outputs/results/permutation_importance.json")
    group_path = resolve_path("outputs/results/group_metrics.json")
    group_metrics = read_json("outputs/results/group_metrics.json") if group_path.exists() else {}
    source_audit_path = resolve_path("outputs/results/source_group_audit.json")
    source_audit = read_json("outputs/results/source_group_audit.json") if source_audit_path.exists() else {}
    predictions_path = resolve_path("outputs/results/predictions.csv")
    error_analysis = {}
    if metadata["task"] == "regression" and predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
        ape = predictions["candidate_absolute_percentage_error"]
        bins = [-np.inf, 2000.0, 10000.0, 20000.0, np.inf]
        labels = ["<2000", "2000-10000", "10000-20000", ">=20000"]
        predictions["actual_band"] = pd.cut(
            predictions["actual"],
            bins=bins,
            labels=labels,
            right=False,
        )
        band_summary = (
            predictions.groupby("actual_band", observed=True)
            .agg(
                count=("actual", "size"),
                mape_percent=("candidate_absolute_percentage_error", "mean"),
                median_ape_percent=("candidate_absolute_percentage_error", "median"),
            )
            .reset_index()
        )
        band_summary["actual_band"] = band_summary["actual_band"].astype(str)
        error_analysis = {
            "ape_quantiles_percent": {
                "p50": float(ape.quantile(0.50)),
                "p75": float(ape.quantile(0.75)),
                "p90": float(ape.quantile(0.90)),
                "p95": float(ape.quantile(0.95)),
                "p99": float(ape.quantile(0.99)),
            },
            "rows_above_50_percent_error": int((ape > 50).sum()),
            "rows_above_100_percent_error": int((ape > 100).sum()),
            "error_by_actual_band": band_summary.to_dict(orient="records"),
        }
        write_json(error_analysis, "outputs/results/error_analysis.json")

    lines = [
        "# Evaluation summary",
        "",
        "## Experiment setup",
        "",
        f"- Task: `{metadata['task']}`",
        f"- Target: `{metadata['target_column']}`",
        f"- Input file: `{metadata['input_file']}`",
        f"- Train rows: {metadata['train_rows']}",
        f"- Test rows: {metadata['test_rows']}",
        f"- Random seed: {metadata['random_seed']}",
        f"- Stratification field: `{metadata.get('strata_column')}`",
        f"- Baseline: {metadata['baseline_model']}",
        f"- Candidate: {metadata['candidate_model']}",
        "",
        "## Model comparison",
        "",
        "| Model | Primary metrics |",
        "|---|---|",
    ]
    for model_name in ("baseline", "candidate"):
        metric_text = ", ".join(
            f"{name}={value:.4f}"
            for name, value in metrics[model_name].items()
            if isinstance(value, (int, float))
        )
        lines.append(f"| {model_name.title()} | {metric_text} |")

    if group_metrics:
        lines.extend(
            [
                "",
                "## Candidate error by refrigerant",
                "",
                "| Refrigerant | Test rows | MAPE (%) | RMSE | R2 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name in sorted(
            group_metrics,
            key=lambda key: group_metrics[key].get("mape_percent", 0.0),
            reverse=True,
        ):
            value = group_metrics[name]
            lines.append(
                f"| {name} | {value['count']} | "
                f"{value.get('mape_percent', float('nan')):.2f} | "
                f"{value.get('rmse', float('nan')):.1f} | "
                f"{value.get('r2', float('nan')):.4f} |"
            )

    if source_audit:
        candidate = source_audit["metrics"]["candidate"]
        baseline = source_audit["metrics"]["baseline"]
        lines.extend(
            [
                "",
                "## Unseen-source robustness check",
                "",
                f"The grouped audit held out whole experimental source sheets while "
                f"restricting evaluation to refrigerants represented by at least two sources. "
                f"It used {source_audit['train_rows']} training rows and "
                f"{source_audit['test_rows']} test rows from {len(source_audit['test_sources'])} "
                f"held-out sources.",
                "",
                f"- Baseline MAPE: {baseline['mape_percent']:.2f}%",
                f"- Candidate MAPE: {candidate['mape_percent']:.2f}%",
                f"- Candidate RMSE: {candidate['rmse']:.1f} W/(m2 K)",
                f"- Candidate R2: {candidate['r2']:.4f}",
            ]
        )

    if error_analysis:
        lines.extend(
            [
                "",
                "## Error concentration",
                "",
                "Candidate absolute percentage error quantiles: "
                f"median {error_analysis['ape_quantiles_percent']['p50']:.2f}%, "
                f"90th percentile {error_analysis['ape_quantiles_percent']['p90']:.2f}%, "
                f"95th percentile {error_analysis['ape_quantiles_percent']['p95']:.2f}%, "
                f"99th percentile {error_analysis['ape_quantiles_percent']['p99']:.2f}%.",
                "",
                "| Actual HTC band | Test rows | MAPE (%) | Median APE (%) |",
                "|---|---:|---:|---:|",
            ]
        )
        for band in error_analysis["error_by_actual_band"]:
            lines.append(
                f"| {band['actual_band']} | {band['count']} | "
                f"{band['mape_percent']:.2f} | {band['median_ape_percent']:.2f} |"
            )
        lines.extend(
            [
                "",
                f"{error_analysis['rows_above_50_percent_error']} predictions "
                f"({error_analysis['rows_above_50_percent_error'] / metadata['test_rows']:.1%}) "
                f"exceed 50% APE, and {error_analysis['rows_above_100_percent_error']} "
                f"({error_analysis['rows_above_100_percent_error'] / metadata['test_rows']:.1%}) "
                "exceed 100% APE. Error is therefore strongly concentrated in a small subset "
                "of low-heat-transfer observations rather than spread uniformly.",
            ]
        )

    lines.extend(
        [
            "",
            "## Permutation importance",
            "",
            "| Rank | Feature | Mean MAE increase | Standard deviation |",
            "|---:|---|---:|---:|",
        ]
    )
    for rank, item in enumerate(importance[:7], start=1):
        lines.append(
            f"| {rank} | `{item['feature']}` | "
            f"{item['importance_mean']:.2f} | {item['importance_std']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            "- These results show predictive association, not causal effects.",
            "- The workbook contains six physical variables rather than the full "
            "dimensionless-group set used in the source paper, so it does not reproduce "
            "the paper's Kim & Mudawar correlation or full EBM analysis.",
            "- Saturation temperature and saturation pressure are correlated and encode "
            "refrigerant thermophysical differences. Their permutation importances should "
            "be interpreted jointly rather than as independent causal effects.",
            "- Review errors by refrigerant and examine high-error cases before making "
            "engineering recommendations.",
            "",
        ]
    )
    output_path = resolve_path("outputs/results/evaluation_summary.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    write_json(
        {
            "evaluation_summary_written": "outputs/results/evaluation_summary.md",
            "metrics_file": "outputs/results/metrics.json",
        },
        "outputs/results/evaluation_run.json",
    )
    print(f"Evaluation summary: {output_path}")
    return str(output_path)


def main() -> None:
    """Parse command-line arguments and create the evaluation summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/case1.json",
        help="Path to the JSON project configuration.",
    )
    args = parser.parse_args()
    evaluate_summary(args.config)


if __name__ == "__main__":
    main()

