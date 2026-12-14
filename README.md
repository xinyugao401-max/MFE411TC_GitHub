# MFE411TC Manufacturing Analytics Project

This repository contains the reproducible analysis for the MFE411TC individual project.

## Project status

**TODO:** Replace the placeholders below with the approved scenario and final project details.

- **Scenario:** `[Insert approved scenario]`
- **Analytical question:** `[What is predicted, classified, clustered, or optimized?]`
- **Target user:** `[Who will use the result?]`
- **Decision supported:** `[What decision will the result improve?]`
- **Primary metric:** `[Recall, F1, MAE, RMSE, latency, etc.]`
- **Baseline:** `[Simple rule, historical average, majority class, etc.]`
- **Proposed approach:** `[Explain the main improvement over the baseline]`

The final research question should be focused and measurable rather than a copy of the scenario title.

## Repository structure

```text
.
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- configs/
|   |-- demo.json
|   `-- project_template.json
|-- data/
|   |-- README.md
|   |-- raw/
|   `-- processed/
|-- notebooks/
|   `-- README.md
|-- src/
|   |-- common.py
|   |-- evaluate.py
|   |-- make_demo_data.py
|   |-- modeling.py
|   |-- prepare_data.py
|   `-- train.py
|-- outputs/
|   |-- figures/
|   |-- models/
|   `-- results/
`-- tests/
    `-- test_modeling.py
```

## Environment

This project was checked with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Quick demo

The repository includes a synthetic manufacturing dataset generator. It is used only to verify that the workflow runs; it is not the coursework dataset.

```bash
python src/make_demo_data.py
python src/prepare_data.py --config configs/demo.json
python src/train.py --config configs/demo.json
python src/evaluate.py --config configs/demo.json
python -m unittest discover -s tests -v
```

Generated outputs:

- `outputs/results/prepare_summary.json`
- `outputs/results/metrics.json`
- `outputs/results/model_metadata.json`
- `outputs/results/predictions.csv`
- `outputs/results/evaluation_summary.md`
- `outputs/figures/classification_confusion_matrix.png` or `regression_predictions.png`

## Using the real coursework data

1. Copy `configs/project_template.json` to `configs/project.json`.
2. Set `input_csv`, `prepared_csv`, `target_column`, `task`, and `drop_columns`.
3. Put the dataset in an approved location. Do **not** add restricted raw data to Git.
4. Run:

```bash
python src/prepare_data.py --config configs/project.json
python src/train.py --config configs/project.json
python src/evaluate.py --config configs/project.json
```

For time-dependent manufacturing data, set `time_column` to use a chronological train/test split.

## Data and confidentiality

- Raw and processed datasets are excluded by `.gitignore`.
- Do not commit confidential scenario text, Box links, personal records, credentials, or private absolute paths.
- Keep only anonymized or aggregated examples that are approved for sharing.
- The code should read data from a relative, configurable location.

## Reproducibility

The training pipeline records:

- train/test sizes
- random seed
- feature columns
- target classes where applicable
- model settings
- primary and secondary metrics
- predictions for the held-out test set

The default template trains two models:

1. A simple reference baseline.
2. A distance-weighted k-nearest-neighbours candidate implemented with NumPy.

The candidate is a starting point. Replace or extend it when the chosen scenario requires a more suitable forecasting, anomaly-detection, clustering, recommendation, or optimization method.

## Responsible use

Review the coursework instructions and module guidance before deploying any result. Clearly state:

- data leakage controls
- model limitations
- uncertainty and error analysis
- privacy and security considerations
- human oversight requirements
- conditions under which the recommendation should not be used

## Report alignment

Keep the following items consistent across the report, presentation, and repository:

- the analytical question
- data preparation decisions
- train/validation/test design
- baseline and candidate models
- reported metrics
- figure and table values
- limitations and recommendations

## AI assistance

If generative AI is used, follow the current university and module rules. Declare the tool, purpose, and verification method using the required template.

