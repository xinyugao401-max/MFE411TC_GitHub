# Evaluation summary

## Experiment setup

- Task: `regression`
- Target: `h_w_m2k`
- Input file: `data/raw/case1/boiling_data.xlsx`
- Train rows: 13137
- Test rows: 3285
- Random seed: 42
- Stratification field: `refrigerant`
- Baseline: Ridge regression
- Candidate: histogram gradient-boosting regressor

## Model comparison

| Model | Primary metrics |
|---|---|
| Baseline | mape_percent=37.4911, median_ape_percent=21.6957, rmse=3962.4274, mae=2665.8407, r2=0.6380, within_10_percent=25.5708, within_15_percent=36.7123 |
| Candidate | mape_percent=11.8061, median_ape_percent=6.7523, rmse=1463.7438, mae=885.3055, r2=0.9506, within_10_percent=64.7793, within_15_percent=79.0868 |

## Candidate error by refrigerant

| Refrigerant | Test rows | MAPE (%) | RMSE | R2 |
|---|---:|---:|---:|---:|
| R290 | 28 | 28.09 | 782.0 | 0.4274 |
| R32 | 22 | 20.00 | 1662.9 | -0.2363 |
| R407C | 38 | 16.26 | 1415.7 | 0.2052 |
| R1234yf | 245 | 16.17 | 942.2 | 0.9190 |
| Water | 10 | 14.98 | 3117.9 | 0.5095 |
| R22 | 431 | 13.60 | 1171.0 | 0.9143 |
| CO2 | 523 | 12.86 | 2614.6 | 0.9017 |
| R245fa | 206 | 12.56 | 1517.8 | 0.8829 |
| R134a | 1026 | 10.96 | 1177.7 | 0.9209 |
| R236fa | 103 | 10.46 | 591.3 | 0.8956 |
| R1234ze(E) | 339 | 8.81 | 706.1 | 0.9722 |
| R410A | 63 | 8.71 | 1006.0 | 0.9565 |
| Ammonia | 36 | 7.33 | 1145.9 | 0.8653 |
| R600a | 215 | 7.12 | 939.1 | 0.9772 |

## Unseen-source robustness check

The grouped audit held out whole experimental source sheets while restricting evaluation to refrigerants represented by at least two sources. It used 8334 training rows and 6910 test rows from 16 held-out sources.

- Baseline MAPE: 49.21%
- Candidate MAPE: 44.68%
- Candidate RMSE: 3962.9 W/(m2 K)
- Candidate R2: 0.2917

## Error concentration

Candidate absolute percentage error quantiles: median 6.75%, 90th percentile 23.02%, 95th percentile 32.25%, 99th percentile 92.95%.

| Actual HTC band | Test rows | MAPE (%) | Median APE (%) |
|---|---:|---:|---:|
| <2000 | 95 | 55.25 | 21.25 |
| 2000-10000 | 1982 | 11.85 | 7.17 |
| 10000-20000 | 952 | 8.38 | 5.65 |
| >=20000 | 256 | 8.10 | 6.18 |

83 predictions (2.5%) exceed 50% APE, and 27 (0.8%) exceed 100% APE. Error is therefore strongly concentrated in a small subset of low-heat-transfer observations rather than spread uniformly.

## Permutation importance

| Rank | Feature | Mean MAE increase | Standard deviation |
|---:|---|---:|---:|
| 1 | `q_kw_m2` | 2240.62 | 20.45 |
| 2 | `p_sat_pa` | 2124.13 | 32.42 |
| 3 | `quality` | 1710.46 | 28.00 |
| 4 | `g_kg_m2s` | 1633.81 | 28.02 |
| 5 | `dh_mm` | 813.97 | 13.60 |
| 6 | `t_sat_k` | 473.01 | 1.83 |
| 7 | `refrigerant` | 404.47 | 8.74 |

## Interpretation guardrails

- These results show predictive association, not causal effects.
- The workbook contains six physical variables rather than the full dimensionless-group set used in the source paper, so it does not reproduce the paper's Kim & Mudawar correlation or full EBM analysis.
- Saturation temperature and saturation pressure are correlated and encode refrigerant thermophysical differences. Their permutation importances should be interpreted jointly rather than as independent causal effects.
- Review errors by refrigerant and examine high-error cases before making engineering recommendations.
