# Evaluation Report: Asteroid Threat Classifier

Generated at: 2026-12-19T12:43:15+00:00

All numbers in this report come from executed runs on real NASA data cached under `data/raw/`.

## 1. Data and Provenance

- Active training source: `jpl_cad`.
- Bulk source: NASA/JPL CNEOS close-approach data (CAD API: all Earth close approaches within 0.3 AU, 2000-01-01 to 2026-12-31) joined with the JPL Small-Body Database NEO table for the PHA label (pha == 'Y'). Diameter range is estimated from H with the CNEOS albedo range 0.05-0.25. NeoWs feed/browse ingestion is implemented in `src/ingest_neows.py` and its cached responses live under `data/raw/neows/`.
- Rows after validation: 83,620 | unique asteroids (`neo_reference_id`): 36,996
- PHA rows: 4,981 (5.96%) | benign rows: 78,639 | imbalance ratio: 15.788
- PHA asteroids: 2,195 of 36,996 (5.93%)
- Close-approach dates: 2000-01-01 to 2026-12-30
- Asteroids with 2 or more close approaches: 43.20% of asteroids; rows from repeat asteroids: 74.87%
- Raw rows read: 83,620 | rejected by schema gate: 0 | duplicates removed: 0

## 2. Splits (grouped by asteroid ID, stratified)

Seed: 42 | Method: `grouped_stratified_holdout` | Zero `neo_reference_id` overlap asserted.

| Split | Rows | Asteroids | PHA rows | PHA rate | PHA asteroids |
| :--- | ---: | ---: | ---: | ---: | ---: |
| train | 58,527 | 25,886 | 3,483 | 5.95% | 1,556 |
| val | 12,545 | 5,586 | 748 | 5.96% | 309 |
| test | 12,548 | 5,524 | 750 | 5.98% | 330 |

## 3. Cross-Validation on the Train Split (StratifiedGroupKFold)

Folds: 5 | Groups: `neo_reference_id` | OOF threshold tuned with recall floor 0.98.

| Model | Tuned | OOF PR-AUC | OOF ROC-AUC | Fold PR-AUC (mean +/- std) | OOF Recall | OOF Precision | OOF F2 | OOF FN |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| logistic_regression | no | 0.9357 | 0.9953 | 0.9351 +/- 0.0144 | 0.9802 | 0.6569 | 0.8924 | 69 |
| random_forest | no | 0.9938 | 0.9984 | 0.9940 +/- 0.0048 | 0.9891 | 0.9877 | 0.9888 | 38 |
| xgboost | yes | 0.9963 | 0.9992 | 0.9964 +/- 0.0037 | 0.9888 | 0.9770 | 0.9864 | 39 |
| lightgbm | yes | 0.9966 | 0.9995 | 0.9970 +/- 0.0025 | 0.9885 | 0.9877 | 0.9883 | 40 |

## 4. Validation Tuning and Model Selection

Each model is fitted on the train split only. Its threshold is tuned on the validation split: maximize F2 subject to recall >= the floor.

| Model | Val PR-AUC | Val ROC-AUC | Val threshold | Val Recall | Val Precision | Val F2 | Val FN | Val FP | Recall floor met |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| logistic_regression | 0.9300 | 0.9940 | 0.409233 | 0.9853 | 0.5929 | 0.8701 | 11 | 506 | yes |
| random_forest | 0.9910 | 0.9963 | 0.035742 | 0.9880 | 0.9307 | 0.9760 | 9 | 55 | yes |
| xgboost | 0.9968 | 0.9998 | 0.025347 | 0.9866 | 0.9044 | 0.9690 | 10 | 78 | yes |
| lightgbm | 0.9966 | 0.9998 | 0.067984 | 0.9906 | 0.9263 | 0.9771 | 7 | 59 | yes |

Selected model: **xgboost**. Highest validation PR-AUC (0.9968) among models that reach the recall floor at their validation-tuned threshold; tie-break is validation F2.

Tuned hyper-parameters:

```json
{
  "n_estimators": 500,
  "learning_rate": 0.028119331952322607,
  "max_depth": 6,
  "min_child_weight": 4.7082199257508845,
  "subsample": 0.6698707687555834,
  "colsample_bytree": 0.764472378309653,
  "reg_lambda": 5.901158509152903,
  "n_jobs": -1
}
```

## 5. Probability Calibration

- Method attempted: `isotonic` fitted on the validation split around the frozen base model.
- Validation raw: ECE = 0.0019, Brier = 0.0024
- Validation calibrated (3-fold out-of-fold on validation): ECE = 0.0012, Brier = 0.0024
- Calibration applied: **yes**. Reason: Calibration was applied: out-of-fold validation ECE improved (0.001865 -> 0.001168) and Brier stayed within the 2% tolerance (0.002371 -> 0.002400).
- Hold-out test ECE: 0.0015 (raw model output at the same threshold: 0.0013)
- Hold-out test Brier: 0.0014 (raw model output: 0.0014)

## 6. Locked Hold-Out Test Evaluation (single run)

Decision threshold tau* = **0.160714** (tuned on validation only) | watchlist tier boundary = 0.080357

| Metric | Value |
| :--- | ---: |
| Recall (primary) | 0.9920 |
| F2-score | 0.9746 |
| PR-AUC | 0.9958 |
| ROC-AUC | 0.9998 |
| Precision | 0.9106 |
| Brier score | 0.0014 |
| False negatives | 6 of 750 PHA rows |
| False positives | 73 of 11798 benign rows |
| True positives / True negatives | 744 / 11725 |
| Test rows / PHA rows | 12548 / 750 |

Confusion matrix (rows = actual, columns = predicted):

| | Predicted benign | Predicted hazardous |
| :--- | ---: | ---: |
| Actual benign | 11725 | 73 |
| Actual PHA | 6 | 744 |

## 7. False-Negative Error Analysis

False negatives on the hold-out test set: **6**. The complete list is in `outputs/false_negative_audit.csv`.

| Asteroid | Date | H | Mean diameter (km) | v_rel (km/s) | Miss distance (AU) | Hazard probability |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 2002 AS4 | 2002-01-01 | 22.26 | 0.1519 | 29.57 | 0.03805 | 0.1562 |
| 2004 HG12 | 2004-04-23 | 22.54 | 0.1335 | 15.39 | 0.07850 | 0.1562 |
| 2002 AS4 | 2012-12-31 | 22.26 | 0.1519 | 28.59 | 0.05426 | 0.1562 |
| 2017 JE3 | 2004-09-18 | 22.02 | 0.1696 | 11.09 | 0.13832 | 0.1562 |
| 2002 AS4 | 2023-12-30 | 22.26 | 0.1519 | 27.26 | 0.09571 | 0.1562 |
| 2000 WH10 | 2000-11-25 | 22.42 | 0.1411 | 14.82 | 0.05691 | 0.1429 |

Reading the table: a missed PHA is usually an asteroid whose close-approach geometry and orbital elements look benign (large miss distance, small estimated diameter, slow relative velocity, low eccentricity or high inclination). The v2 model sees JPL SBDB MOID, eccentricity, perihelion distance and inclination, which reduces but does not remove these misses.

## 8. SHAP Global Importance

Mean absolute TreeSHAP value (log-odds scale) on the hold-out test rows:

| Rank | Feature | Mean absolute SHAP | Mean signed SHAP |
| ---: | :--- | ---: | ---: |
| 1 | absolute_magnitude_h | 4.6906 | -3.7641 |
| 2 | diam_mean_km | 2.0151 | -1.5956 |
| 3 | moid_au | 1.6489 | -1.1562 |
| 4 | log_kinetic_energy_mt | 0.5567 | -0.5005 |
| 5 | log_moid_au | 0.5245 | -0.3601 |
| 6 | diam_spread_km | 0.4288 | -0.3328 |
| 7 | perihelion_au | 0.2525 | -0.2105 |
| 8 | log_diam_km | 0.1905 | -0.1542 |
| 9 | inclination_deg | 0.1839 | -0.1206 |
| 10 | eccentricity | 0.1700 | -0.1441 |
| 11 | aphelion_au | 0.1118 | -0.0878 |
| 12 | semi_major_axis_au | 0.1095 | -0.0996 |
| 13 | miss_distance_au | 0.0714 | -0.0397 |
| 14 | rel_velocity_kps | 0.0595 | -0.0078 |
| 15 | velocity_to_lunar_dist | 0.0376 | -0.0311 |
| 16 | orbital_period_y | 0.0271 | -0.0227 |
| 17 | log_miss_au | 0.0129 | -0.0086 |
| 18 | log_miss_km | 0.0097 | -0.0061 |

SHAP additivity check on test rows: max |sigmoid(base + sum(SHAP)) - model probability| = 0.000000

## 9. Artifacts

- `configs/config.yaml`
- `data/processed/asteroid_features.parquet`
- `data/splits/train_ids.json`
- `data/splits/val_ids.json`
- `data/splits/test_ids.json`
- `data/splits/split_manifest.json`
- `models/best_model.joblib`
- `models/preprocessor.joblib`
- `models/calibrator.joblib`
- `models/threshold.json`
- `models/shap_explainer.joblib`
- `models/model_metadata.json`
- `outputs/figures/pr_curve.png`
- `outputs/figures/roc_curve.png`
- `outputs/figures/confusion_matrix.png`
- `outputs/figures/calibration_plot.png`
- `outputs/figures/shap_summary.png`
- `outputs/figures/shap_global_importance.png`
- `outputs/false_negative_audit.csv`
- `outputs/reports/model_comparison.json`
- `outputs/reports/evaluation_metrics.json`
- `outputs/reports/evaluation_report.md`
- `outputs/reports/shap_global_importance.json`
- `outputs/reports/shap_local_examples.json`

## 10. Reproduce

```powershell
. .venv\Scripts\Activate.ps1
python -m src.ingest_neows jpl
python -m src.features --source jpl_cad
python -m src.split_data
python -m src.train
python -m src.evaluate
python -m src.explain
python -m pytest -q
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The hold-out test split was used once, after model selection, calibration and threshold tuning were frozen.
