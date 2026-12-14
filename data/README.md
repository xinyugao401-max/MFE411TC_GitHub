# Data directory

Do not commit restricted coursework data to this repository.

## Expected workflow

1. Place the approved dataset in `data/raw/` on your local computer.
2. Run `src/prepare_data.py` with the appropriate JSON configuration.
3. The cleaned dataset is written to `data/processed/`.

Both directories are ignored by Git except for their `.gitkeep` files.

## Configuration fields

- `input_csv`: relative path to the raw CSV file.
- `prepared_csv`: relative path for the cleaned CSV file.
- `target_column`: name of the prediction or classification target.
- `task`: `classification` or `regression`.
- `time_column`: optional column used for a chronological split.
- `drop_columns`: identifiers or fields that must not be used as model inputs.
- `test_size`: proportion of observations assigned to the test set.
- `random_seed`: seed used for a reproducible random split.
- `k_neighbors`: number of neighbours used by the candidate model.

## Data-governance reminders

- Do not add Box sharing links to the repository.
- Do not upload identifiable records or commercially sensitive information.
- Remove credentials and absolute private paths from code and notebooks.
- Report only aggregated figures and results that cannot reveal restricted records.

