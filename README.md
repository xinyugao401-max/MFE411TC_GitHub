# MFE411TC Manufacturing Analytics Project

This repository contains the reproducible analysis for the MFE411TC individual project, using **Case 1: Micro-Channel Flow Boiling Heat Transfer Data**.

## Project definition

- **Scenario:** Prediction of micro-channel flow-boiling heat transfer coefficient.
- **Analytical question:** How accurately can refrigerant-aware models predict the heat transfer coefficient from six physical operating and geometry variables, and which variables most strongly affect held-out prediction error?
- **Target variable:** Heat transfer coefficient, `h_W_m2K` [W/(m² K)].
- **Target users:** Thermal-management engineers and heat-exchanger designers.
- **Decision supported:** Preliminary screening of refrigerant and operating-condition combinations before expensive experimental testing.
- **Primary metric:** Mean absolute percentage error (MAPE).
- **Secondary metrics:** RMSE, MAE, R², median absolute percentage error, and the percentages of predictions within ±10% and ±15%.
- **Baseline:** Ridge regression with one-hot refrigerant encoding.
- **Candidate:** Histogram gradient-boosting regression.
- **Interpretation:** Permutation importance measured by the increase in held-out MAE after permuting each original input feature.

## Dataset summary

The approved workbook contains:

- 16,440 experimental observations
- 14 refrigerant labels
- 37 experimental source sheets
- Six physical input variables: saturation temperature, saturation pressure, mass flux, heat flux, hydraulic diameter, and vapor quality
- One categorical refrigerant identifier
- One continuous target: heat transfer coefficient

Data-audit findings:

- No missing values were found in the selected columns.
- 18 exact duplicate rows were removed during preparation.
- The final cleaned dataset contains 16,422 observations.
- All selected physical variables are positive and finite.
- `refrigerant_original` duplicates the purpose of `refrigerant` and is excluded from model inputs.
- `T_sat_C` and `P_sat_MPa` duplicate other units of already included variables and are excluded.
- `source_sheet` is retained only for leakage and robustness analysis, not as a model feature.

Raw and processed datasets remain outside Git and are not published in this repository.

## Method

### Data split

- Final hold-out test size: 20%.
- Random seed: 42.
- Split is stratified by refrigerant so all 14 refrigerants remain represented in training and test data.
- Training rows: 13,137.
- Test rows: 3,285.

### Models

Both models use the same preprocessing:

1. Median imputation for numeric variables.
2. Standardization for the linear model.
3. One-hot encoding of refrigerant for both models.

The baseline is Ridge regression. The candidate is histogram gradient boosting. Both are evaluated on the identical held-out test set.

### Leakage and robustness audit

A separate grouped-source audit holds out entire experimental source sheets for refrigerants represented by at least two sources. This tests whether the model still performs when the test set does not share the same experimental sources as the training set.

The audit uses 8,334 training rows and 6,910 test rows from 16 held-out sources and eight refrigerant groups with at least two sources.

## Current results

The current results are generated from the approved workbook with the reproducible pipeline in this repository.

### Refrigerant-stratified hold-out test

| Model | MAPE (%) | Median APE (%) | RMSE [W/(m² K)] | MAE [W/(m² K)] | R² | Within ±10% | Within ±15% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ridge baseline | 37.49 | 21.70 | 3,962.4 | 2,665.8 | 0.6380 | 25.6% | 36.7% |
| Gradient-boosting candidate | 11.81 | 6.75 | 1,463.7 | 885.3 | 0.9506 | 64.8% | 79.1% |

The candidate reduces MAPE by 68.5% relative to the Ridge baseline and raises R² from 0.638 to 0.951.

### Error variation by refrigerant

The largest candidate-model errors occur for R290 (MAPE 28.1%), R32 (20.0%), R407C (16.3%), R1234yf (16.2%), and Water (15.0%). The lowest errors occur for R600a (7.1%), Ammonia (7.3%), R410A (8.7%), and R1234ze(E) (8.8%).

These differences suggest that a single global model should not be assumed to perform equally across fluids. Small test samples for R290, R32, R407C, Water, and Ammonia also make their estimates less stable.

### Error concentration and low-HTC regime

The median candidate absolute percentage error is 6.75%, but the upper tail is much larger: the 90th percentile is 23.02%, the 95th percentile is 32.25%, and the 99th percentile is 92.95%. Of 3,285 test predictions, 83 (2.5%) exceed 50% error and 27 (0.8%) exceed 100% error.

Error is concentrated at very low heat-transfer coefficients. For actual values below 2,000 W/(m² K), MAPE is 55.25% over 95 observations, compared with 11.85% at 2,000-10,000, 8.38% at 10,000-20,000, and 8.10% above 20,000. This indicates a systematic over-prediction problem near the lower performance boundary and should be discussed explicitly as a limitation.

### Global feature importance

Permutation importance ranks the variables as follows:

1. Heat flux, `q_kw_m2`
2. Saturation pressure, `p_sat_pa`
3. Vapor quality, `quality`
4. Mass flux, `g_kg_m2s`
5. Hydraulic diameter, `dh_mm`
6. Saturation temperature, `t_sat_k`
7. Refrigerant identity, `refrigerant`

Saturation temperature and saturation pressure are closely related and carry refrigerant thermophysical information. Their importance should therefore be interpreted jointly rather than as independent causal effects.

### Unseen-source robustness check

When entire experimental sources are held out, the candidate MAPE rises from 11.81% to 44.68%, and R² falls from 0.951 to 0.292. The baseline MAPE is 49.21% in the same audit.

This is an important limitation: the main stratified split measures interpolation within the assembled dataset, while the source-group audit measures transfer to unseen experimental studies. The large degradation indicates source-level heterogeneity and domain shift. The model should not be used as a stand-alone engineering decision tool without additional external validation.

## Reproduction

### Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the approved Case 1 analysis

Place the approved workbook locally at:

```text
data/raw/case1/boiling_data.xlsx
```

The directory is ignored by Git and must not be uploaded to the public repository.

Run:

```bash
python src/prepare_data.py --config configs/case1.json
python src/train.py --config configs/case1.json
python src/group_audit.py --config configs/case1.json
python src/evaluate.py --config configs/case1.json
python -m unittest discover -s tests -v
```

### Main outputs

- `outputs/results/prepare_summary.json`
- `outputs/results/metrics.json`
- `outputs/results/group_metrics.json`
- `outputs/results/source_group_audit.json`
- `outputs/results/error_analysis.json`
- `outputs/results/permutation_importance.json`
- `outputs/results/evaluation_summary.md`
- `outputs/figures/parity_baseline_vs_candidate.png`
- `outputs/figures/mape_by_refrigerant.png`
- `outputs/figures/permutation_importance.png`

The fitted model bundle is written to `outputs/models/case1_model_bundle.joblib` and is excluded from Git because it is a generated binary artefact.

Row-level prediction files (`outputs/results/predictions.csv` and `outputs/results/source_group_predictions.csv`) are generated locally for error analysis but are excluded from Git because they contain individual measured target values from the restricted workbook.

## Repository structure

```text
.
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- configs/
|   |-- case1.json
|   |-- demo.json
|   `-- project_template.json
|-- data/
|   |-- README.md
|   |-- raw/
|   `-- processed/
|-- docs/
|   `-- GITHUB_DESKTOP_中文指南.md
|-- notebooks/
|   `-- README.md
|-- src/
|   |-- common.py
|   |-- evaluate.py
|   |-- group_audit.py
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

## Data and confidentiality

- Raw and processed datasets are excluded through `.gitignore`.
- Do not commit confidential scenario text, Box links, personal records, credentials, or private absolute paths.
- Keep only anonymized or aggregated examples that are approved for sharing.
- The submitted code reads data from a relative, configurable path.

## Interpretation and responsible use

- Results show predictive association, not causal effects.
- The workbook does not contain the full dimensionless-group and thermophysical-property set used in the source paper. Therefore, this project does not reproduce the paper's Kim & Mudawar correlation or full EBM interaction analysis.
- The source-group audit shows substantial degradation under domain shift. Further validation with new publications, apparatuses, and operating conditions is required.
- High-error refrigerant groups should not be treated as equally reliable as low-error groups.
- Use the model as decision support alongside physical understanding and laboratory verification.

## Report alignment

Keep the following consistent across the report, presentation, repository, and final submission:

- the stated analytical question
- the six physical inputs plus refrigerant identity
- exact duplicate removal and excluded columns
- 20% stratified hold-out split, seed 42, and source-group audit
- baseline and candidate model definitions
- MAPE, RMSE, MAE, R², and accuracy-band values
- per-refrigerant limitations
- permutation-importance interpretation
- source-split robustness result

## AI assistance

If generative AI is used, follow the current university and module rules. Declare the tool, purpose, and verification method using the required template.
