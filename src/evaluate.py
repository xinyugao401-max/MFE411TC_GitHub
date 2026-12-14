"""Create a readable Markdown summary from stored experiment metrics."""

from __future__ import annotations

import argparse
import json

from common import load_config, resolve_path, write_json


def evaluate_summary(config_path: str) -> str:
    """Write a compact baseline-versus-candidate comparison."""
    config = load_config(config_path)
    del config
    metrics_path = resolve_path("outputs/results/metrics.json")
    metadata_path = resolve_path("outputs/results/model_metadata.json")
    if not metrics_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Train the models before generating the evaluation summary.")

    with metrics_path.open("r", encoding="utf-8") as stream:
        metrics = json.load(stream)
    with metadata_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    lines = [
        "# Evaluation summary",
        "",
        f"- Task: `{metadata['task']}`",
        f"- Target: `{metadata['target_column']}`",
        f"- Train rows: {metadata['train_rows']}",
        f"- Test rows: {metadata['test_rows']}",
        f"- Random seed: {metadata['random_seed']}",
        f"- Candidate model: {metadata['model_family']}",
        "",
        "| Model | Metrics |",
        "|---|---|",
    ]
    for model_name in ("baseline", "candidate"):
        metric_text = ", ".join(
            f"{name}={value:.4f}"
            for name, value in metrics[model_name].items()
            if isinstance(value, (int, float))
        )
        lines.append(f"| {model_name.title()} | {metric_text} |")

    lines.extend(
        [
            "",
            "Use the held-out predictions and diagnostic figure for error analysis. "
            "Do not claim causality from predictive performance alone.",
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
        default="configs/demo.json",
        help="Path to the JSON project configuration.",
    )
    args = parser.parse_args()
    evaluate_summary(args.config)


if __name__ == "__main__":
    main()

