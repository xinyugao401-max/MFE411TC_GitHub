# Data directory

Do not commit restricted coursework data to this repository.

## Case 1 local location

The approved workbook is stored locally at:

```text
data/raw/case1/boiling_data.xlsx
```

The scenario presentation and source paper are stored locally under:

```text
data/raw/case1/instructions/
```

These paths are excluded by `.gitignore` and are not published on GitHub.

## Expected workflow

1. Keep the approved workbook in `data/raw/case1/`.
2. Run `src/prepare_data.py --config configs/case1.json`.
3. The cleaned dataset is written to `data/processed/case1_prepared.csv`.
4. Run training, the grouped-source audit, and evaluation using the commands in the root README.

## Case 1 input structure

- Workbook sheet: `All_Data`
- Header row: row 2 in the Excel worksheet
- Target: `h_W_m2K`
- Physical features: `T_sat_K`, `P_sat_Pa`, `G_kg_m2s`, `q_kW_m2`, `Dh_mm`, `quality`
- Categorical feature: `refrigerant`
- Audit-only field: `source_sheet`

## Configuration fields

- `input_file`: relative path to the raw CSV, XLSX, or XLS file.
- `sheet_name`: worksheet name for Excel input.
- `header_row`: zero-based header row index for Excel input.
- `prepared_csv`: relative path for the cleaned CSV file.
- `target_column`: name of the prediction or classification target.
- `task`: `classification` or `regression`.
- `feature_columns`: columns permitted as model inputs.
- `categorical_columns`: columns that require one-hot encoding.
- `strata_column`: optional grouping variable used to stratify the train/test split.
- `source_sheet_column`: audit-only source identifier used for leakage checks.
- `drop_columns`: duplicate units or identifiers excluded from model inputs.
- `test_size`: proportion of observations assigned to the test set.
- `random_seed`: seed used for reproducible sampling and model training.

## Data-governance reminders

- Do not add Box sharing links to the repository.
- Do not upload identifiable records or commercially sensitive information.
- Remove credentials and absolute private paths from code and notebooks.
- Report only aggregated figures and results that cannot reveal restricted records.

