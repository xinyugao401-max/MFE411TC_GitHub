# Notebook guidance

Use notebooks for exploration and explanation, not as the only implementation of the analysis.

Recommended notebook names:

- `01_data_audit.ipynb`
- `02_exploratory_analysis.ipynb`
- `03_model_diagnostics.ipynb`

Move reusable logic into `src/` and call those functions from notebooks. Clear stored outputs before committing if they contain sensitive information or private paths.

