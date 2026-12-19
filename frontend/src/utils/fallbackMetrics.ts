import type { ModelMetrics } from "@/utils/api";

/**
 * Locked v2 hold-out results of the verified training run (18 features:
 * close-approach telemetry + JPL SBDB orbital elements).
 * Used only when the FastAPI service is offline. Every value comes from
 * models/model_metadata.json and outputs/reports/evaluation_metrics.json.
 */
export const FALLBACK_METRICS: ModelMetrics = {
  "model_name": "xgboost",
  "model_class": "XGBClassifier",
  "calibrated": true,
  "threshold": 0.1607142835855484,
  "watchlist_threshold": 0.080357,
  "feature_set": "v2_orbital",
  "orbital_defaults": {
    "moid_au": 0.0227,
    "eccentricity": 0.3378,
    "perihelion_au": 0.862,
    "inclination_deg": 7.56
  },
  "tier_labels": {
    "hazardous": "TIER 1 // ESCALATE",
    "watchlist": "TIER 2 // ENRICH",
    "nominal": "TIER 3 // BENIGN"
  },
  "recall_floor": 0.98,
  "fbeta": 2.0,
  "features": [
    "absolute_magnitude_h",
    "diam_mean_km",
    "diam_spread_km",
    "log_diam_km",
    "rel_velocity_kps",
    "miss_distance_au",
    "log_miss_au",
    "log_miss_km",
    "log_kinetic_energy_mt",
    "velocity_to_lunar_dist",
    "moid_au",
    "log_moid_au",
    "eccentricity",
    "inclination_deg",
    "perihelion_au",
    "semi_major_axis_au",
    "aphelion_au",
    "orbital_period_y"
  ],
  "test": {
    "threshold": 0.1607142835855484,
    "fbeta": 2.0,
    "recall": 0.992,
    "precision": 0.9106487148102815,
    "f2": 0.9745873722818967,
    "fbeta_score": 0.9745873722818967,
    "f1": 0.9495851946394385,
    "accuracy": 0.993704175964297,
    "pr_auc": 0.9957970102207504,
    "roc_auc": 0.9998249420805786,
    "brier": 0.0014023711430213325,
    "false_negatives": 6,
    "false_positives": 73,
    "true_positives": 744,
    "true_negatives": 11725,
    "false_negative_rate": 0.008,
    "false_positive_rate": 0.006187489404983895,
    "support": 12548,
    "positives": 750,
    "positive_rate": 0.05977048135160982
  },
  "test_ece": 0.0015461843224479233,
  "calibration": {
    "method": "isotonic",
    "applied": true,
    "reason": "Calibration was applied: out-of-fold validation ECE improved (0.001865 -> 0.001168) and Brier stayed within the 2% tolerance (0.002371 -> 0.002400).",
    "n_bins_ece": 15,
    "val": {
      "raw_ece": 0.001864553953649348,
      "raw_brier": 0.0023709726948824817,
      "calibrated_oof_ece": 0.001167648203296816,
      "calibrated_oof_brier": 0.0023998296447052094,
      "calibrated_in_sample_ece": 3.088323581168689e-11,
      "calibrated_in_sample_brier": 0.0020696207897772942
    }
  },
  "dataset": {
    "source": "jpl_cad",
    "rows": 83620,
    "unique_asteroids": 36996,
    "pha_rows": 4981,
    "positive_rate_rows": 0.05956708921310691,
    "imbalance_ratio_rows": 15.787793615739812,
    "date_min": "2000-01-01",
    "date_max": "2026-12-30"
  },
  "cv_summary": [
    {
      "model": "logistic_regression",
      "oof_pr_auc": 0.9356548942591212,
      "oof_roc_auc": 0.9953163562121357,
      "oof_recall": 0.9801894918173988,
      "oof_precision": 0.656917452376371,
      "oof_fbeta": 0.8923623817240839,
      "oof_false_negatives": 69,
      "fold_pr_auc_mean": 0.9350835307885351,
      "fold_pr_auc_std": 0.01436639886154925
    },
    {
      "model": "random_forest",
      "oof_pr_auc": 0.993799943290114,
      "oof_roc_auc": 0.9983543064016669,
      "oof_recall": 0.9890898650588573,
      "oof_precision": 0.9876720183486238,
      "oof_fbeta": 0.9888059701492536,
      "oof_false_negatives": 38,
      "fold_pr_auc_mean": 0.9939759004543195,
      "fold_pr_auc_std": 0.004804327910941785
    },
    {
      "model": "xgboost",
      "oof_pr_auc": 0.9962560231254867,
      "oof_roc_auc": 0.9992114574464199,
      "oof_recall": 0.9888027562446167,
      "oof_precision": 0.9770212765957447,
      "oof_fbeta": 0.9864237841553529,
      "oof_false_negatives": 39,
      "fold_pr_auc_mean": 0.9964036786467668,
      "fold_pr_auc_std": 0.0036854403198968927
    },
    {
      "model": "lightgbm",
      "oof_pr_auc": 0.9966459251611938,
      "oof_roc_auc": 0.9994850151252161,
      "oof_recall": 0.9885156474303761,
      "oof_precision": 0.9876649454962708,
      "oof_fbeta": 0.9883453898266161,
      "oof_false_negatives": 40,
      "fold_pr_auc_mean": 0.9969523005124437,
      "fold_pr_auc_std": 0.0025116535284644393
    }
  ],
  "shap": {
    "output_space": "log_odds",
    "base_value": 0.41391879320144653,
    "additivity_max_abs_error": 4.934288734270709e-07,
    "top_features": [
      {
        "rank": 1,
        "feature": "absolute_magnitude_h",
        "mean_abs_shap": 4.690601189820892,
        "mean_signed_shap": -3.76409831800423
      },
      {
        "rank": 2,
        "feature": "diam_mean_km",
        "mean_abs_shap": 2.0150867656602443,
        "mean_signed_shap": -1.5956017381939438
      },
      {
        "rank": 3,
        "feature": "moid_au",
        "mean_abs_shap": 1.648894736963661,
        "mean_signed_shap": -1.1561934864575498
      },
      {
        "rank": 4,
        "feature": "log_kinetic_energy_mt",
        "mean_abs_shap": 0.5566872133321887,
        "mean_signed_shap": -0.5004617932266892
      },
      {
        "rank": 5,
        "feature": "log_moid_au",
        "mean_abs_shap": 0.5244718711948435,
        "mean_signed_shap": -0.3601065410208239
      }
    ]
  },
  "trained_at": "2026-12-19T12:43:15+00:00",
  "version": "1.0.0"
};
