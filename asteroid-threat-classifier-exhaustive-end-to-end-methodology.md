# Comprehensive End-to-End Machine Learning & Planetary Defense Methodology: Asteroid Threat Classifier

> **Resume Highlight:** *"Built a hazardous asteroid classifier on NASA NeoWs data, optimized for recall."*\
> **Primary Data Source:** NASA Near-Earth Object Web Service (NeoWs) REST API (`https://api.nasa.gov/neo/rest/v1/feed`) & JPL Small-Body Lookup API (`/neo/rest/v1/neo/{id}`)\
> **Architecture Standard:** Modular Declarative Pipeline (`SKILL.md` + Shared Core Kernel inspired by `pipeline-tech/plays`) + Multi-Agent Harness via **Everything Claude Code (`affaan-m/everything-claude-code` / ECC)**\
> **Optimization Objective:** Extreme Class-Imbalance Binary Classification — Maximize **Recall ($\ge 0.98$)** and **$F_2$-Score** while preserving calibrated posterior probabilities and zero entity leakage.

---

## Table of Contents

 1. [Executive Summary & Scientific Problem Formulation](#1-executive-summary--scientific-problem-formulation)
 2. [Astrophysical Foundations & NASA PHA Classification Physics](#2-astrophysical-foundations--nasa-pha-classification-physics)
 3. [System Architecture & Modular Core Kernel Pattern](#3-system-architecture--modular-core-kernel-pattern)
 4. [Data Acquisition: Cost-Gated Paginated NASA NeoWs Ingestion Pipeline](#4-data-acquisition-cost-gated-paginated-nasa-neows-ingestion-pipeline)
 5. [Exploratory Data Analysis (EDA) & Class Imbalance Characterization](#5-exploratory-data-analysis-eda--class-imbalance-characterization)
 6. [Feature Engineering, Orbital Mechanics & Data Leakage Prevention](#6-feature-engineering-orbital-mechanics--data-leakage-prevention)
 7. [Reproducibility Protocol, Partitioning (`GroupKFold`) & Resampling](#7-reproducibility-protocol-partitioning-groupkfold--resampling)
 8. [Modeling Methodology, Ensembles & Asymmetric Loss Formulations](#8-modeling-methodology-ensembles--asymmetric-loss-formulations)
 9. [Recall-Centric Threshold Optimization, Calibration & Explainability (SHAP)](#9-recall-centric-threshold-optimization-calibration--explainability-shap)
10. [Production-Grade End-to-End Python Implementation](#10-production-grade-end-to-end-python-implementation)
11. [Hard Guardrails, Circuit Breakers & Failure-Mode Troubleshooting](#11-hard-guardrails-circuit-breakers--failure-mode-troubleshooting)
12. [Multi-Agent Engineering Workflow via ECC (`affaan-m/everything-claude-code`)](#12-multi-agent-engineering-workflow-via-ecc-affaan-meverything-claude-code)

---

## 1. Executive Summary & Scientific Problem Formulation

Near-Earth Objects (NEOs)—asteroids and comets whose orbits bring them within $1.3\text{ AU}$ of the Sun—pose a low-probability, catastrophic-consequence planetary defense risk. NASA's Center for Near-Earth Object Studies (CNEOS) continuously monitors close approaches and flags a rare subset as **Potentially Hazardous Asteroids (PHAs)** (`is_potentially_hazardous_asteroid = True`).

From a statistical machine learning perspective, this project is a **severely imbalanced binary classification problem** ($y_i \in \{0, 1\}$, where the positive class typically represents $< 10\%$ of tracked close-approach records) governed by **highly asymmetric error costs**:

* **False Negative ($FN$ — Missed Threat):** Predicting a genuinely hazardous asteroid as benign. In planetary defense, missing a potential Earth impactor carries unacceptable existential cost.
* **False Positive ($FP$ — False Alarm):** Flagging a benign asteroid as hazardous. This incurs only minor downstream telescope scheduling or follow-up orbit-refinement compute cost.

Accordingly, standard accuracy ($\text{Acc}$) and default probability thresholding ($\tau = 0.50$) are scientifically invalid here. A naive dummy classifier predicting `0` for every asteroid achieves $>90\%$ accuracy while delivering **$0.00\%$ recall**. Our entire pipeline is engineered around maximizing **Recall (Sensitivity)** subject to a controlled False Positive Rate (FPR) and optimizing the **$F_\beta$ score ($\beta = 2$)**.

---

## 2. Astrophysical Foundations & NASA PHA Classification Physics

Understanding the exact physical boundaries used by NASA JPL allows us to engineer high-signal, physically grounded features while avoiding trivial target leakage:

1. **Absolute Magnitude ($H$):** Measures an asteroid's intrinsic brightness as observed from $1\text{ AU}$ away at zero phase angle. Lower $H$ implies a **larger, brighter asteroid**.
2. **Estimated Diameter ($D$):** Inferred from $H$ and geometric albedo $p_v$ (typically ranging from $0.05$ for dark C-type carbonaceous asteroids to $0.25$ for bright S-type silicaceous asteroids):

   $$
   D (\text{km}) = \frac{1329}{\sqrt{p_v}} \cdot 10^{-0.2 H}
   $$
3. **Minimum Orbit Intersection Distance ($\text{MOID}$):** The shortest geometric distance between the osculating Keplerian orbit of the asteroid and Earth's orbit around the Sun.
4. **Formal NASA PHA Definition:** An asteroid is formally designated as a PHA if:

   $$
   \text{MOID} \le 0.05\text{ AU} \quad (\approx 7.48 \times 10^6\text{ km}) \quad \text{AND} \quad H \le 22.0 \quad (D \gtrsim 140\text{ m})
   $$
5. **Relative Velocity ($v_{\text{rel}}$) & Kinetic Energy ($E_k$):** Impact destructiveness scales quadratically with velocity and cubically with diameter. Assuming mean asteroidal bulk density $\rho \approx 2.6 \times 10^3\text{ kg/m}^3$:

   $$
   m = \rho \cdot \frac{4}{3}\pi \left(\frac{\bar{D}}{2}\right)^3, \quad E_k = \frac{1}{2} m v_{\text{rel}}^2
   $$

> **Critical Methodological Distinction (Model Modes):**
>
> * **Mode A — Telemetry-Only Early Warning (Primary ML Benchmark):** Predicts hazard status *exclusively* from close-approach kinematics (`relative_velocity`, `miss_distance`, `estimated_diameter`, `absolute_magnitude_h`) available immediately on first optical sighting, **without** exact long-term $\text{MOID}$.
> * **Mode B — Full Orbital Mechanics (Enriched Model):** Incorporates full Keplerian orbital elements (`eccentricity`, `semi_major_axis`, `inclination`, `ascending_node_longitude`) via the secondary JPL Lookup API.

---

## 3. System Architecture & Modular Core Kernel Pattern

Borrowing the **declarative state-machine architecture** from `pipeline-tech/plays`, we separate reusable system rules from stage-specific execution modules. Rather than building a monolithic Jupyter notebook that silently leaks state, every stage reads from a shared configuration file (`./asteroid-classifier.config.json`) and enforces explicit **Core Directives** and **QA Gates**.

### 3.1 Repository Directory Topology

```text
asteroid-threat-classifier/
├── .claude/ / .cursor/ / .gemini/         # ECC agent harness rules, skills, & hooks
├── asteroid-classifier.config.json        # Persistent state: API keys ref, dates, thresholds
├── configs/
│   └── experiment_config.yaml             # Hyperparameters, CV folds, random seed
├── data/
│   ├── raw/
│   │   ├── neows_feed_snapshots/          # Immutable 7-day JSON chunks from NASA Neo-Feed
│   │   └── jpl_lookup_cache/              # Cached orbital telemetry (idempotent lookups)
│   └── processed/
│       ├── neows_flat_table.parquet       # Normalized, deduplicated close-approach dataset
│       └── splits/                        # GroupKFold manifests (zero neo_id overlap)
├── src/
│   ├── ingestion/
│   │   └── neows_client.py                # Async paginated client with rate-limit backoff
│   ├── features/
│   │   └── orbital_features.py            # Physical, kinetic energy & interaction features
│   ├── models/
│   │   ├── train.py                       # GroupKFold CV + LightGBM/XGBoost/CatBoost
│   │   └── calibrate.py                   # Platt/Isotonic calibration + F2 threshold optimizer
│   ├── evaluation/
│   │   ├── metrics.py                     # Recall, PR-AUC, F2, ECE, McNemar's test
│   │   └── explain.py                     # SHAP global summary & False Negative audit plots
│   └── api/
│       └── main.py                        # FastAPI real-time hazard scoring endpoint
├── tests/
│   └── test_pipeline.py                   # Zero-leakage, schema & recall-gate assertions
├── outputs/
│   ├── checkpoints/                       # Serialized models & scalers (.joblib)
│   └── figures/                           # High-DPI (300 DPI) PR curves & SHAP plots
├── requirements.txt
└── README.md
```

### 3.2 Shared Core Kernel Rules (`core` Directives)

Every stage adheres to five non-negotiable engineering invariants adapted from `pipeline-outbound-core`:

1. **`core: cost-gating` (Two-Stage API Enrichment):** Fetch free/cheap 7-day `Neo-Feed` summaries first, normalize and deduplicate by `neo_reference_id`, and filter strictly to `orbiting_body == "Earth"` **before** issuing expensive secondary per-object `/neo/{id}` orbital lookup calls.
2. **`core: deduplication & exclusions`:** Deduplicate on composite primary key `(neo_reference_id, close_approach_date)`. Strip corrupted records with null diameters, negative miss distances, or `is_sentry_object` leakage fields.
3. **`core: verification` (Deterministic Schema Gate):** Every raw JSON chunk and processed Parquet file must pass strict Pydantic/Pandera schema assertions (dtype checks, physical bounds $H \in [10, 35]$, $v_{\text{rel}} > 0$) before advancing downstream.
4. **`core: tiering` (Risk Alert Routing):**
   * **Tier 1 (Immediate Alert):** $\hat{p} \ge \tau_{\text{tier1}}$ (Recall-optimized threshold $\tau^*$) $\rightarrow$ High-priority telescopic confirmation alert with SHAP factor breakdown.
   * **Tier 2 (Secondary Watchlist):** $\tau_{\text{tier2}} \le \hat{p} < \tau^*$ $\rightarrow$ Automated daily orbital refinement queue.
   * **Tier 3 (Routine Catalog):** $\hat{p} < \tau_{\text{tier2}}$ $\rightarrow$ Archived telemetry with no immediate follow-up.
5. **`core: circuit-breakers`:** If validation **Recall drops below $0.95$** or any `neo_reference_id` appears in both train and validation splits, the CI/training pipeline aborts immediately with a non-zero exit code.

---

## 4. Data Acquisition: Cost-Gated Paginated NASA NeoWs Ingestion Pipeline

### 4.1 Primary Endpoint: `Neo - Feed`

* **Endpoint:** `GET https://api.nasa.gov/neo/rest/v1/feed?start_date=YYYY-MM-DD&end_date=YYYY-MM-DD&api_key=API_KEY`
* **Constraint:** NASA enforces a strict **maximum 7-day span** per request and rate limits of $1,000\text{ requests/hour}$ (for registered keys; $30\text{/hr}$ for `DEMO_KEY`).
* **Idempotent Snapshot Strategy:** Persist each 7-day JSON response verbatim as `data/raw/neows_feed_snapshots/{start}_{end}.json`. If ingestion is interrupted, restarting resumes strictly from missing date chunks without re-fetching completed windows.

### 4.2 Flattening & Schema Normalization

Each JSON response nests records under `near_earth_objects -> [YYYY-MM-DD] -> [array of asteroid objects]`. Flatten into one row per close-approach event retaining:

* **Identifiers:** `neo_reference_id`, `name`, `close_approach_date`, `close_approach_date_full`
* **Physical:** `absolute_magnitude_h`, `estimated_diameter.kilometers.estimated_diameter_min`, `estimated_diameter.kilometers.estimated_diameter_max`
* **Kinematics:** `relative_velocity.kilometers_per_second`, `miss_distance.astronomical`, `miss_distance.lunar`, `miss_distance.kilometers`, `orbiting_body`
* **Target Variable ($y$):** `is_potentially_hazardous_asteroid` (cast to integer `0` or `1`)

---

## 5. Exploratory Data Analysis (EDA) & Class Imbalance Characterization

Before training any estimator, generate a quantitative EDA profile verifying:

1. **Class Imbalance Ratio ($\text{IR}$):**

   $$
   \text{IR} = \frac{N_{y=0}}{N_{y=1}}
   $$

   Typically $\text{IR} \approx 10\text{ to }15$ (roughly $6\%\text{–}9\%$ hazardous asteroids).
2. **Feature Skewness & Dynamic Range:** `miss_distance.kilometers` and `estimated_diameter` span 4–6 orders of magnitude. Applying $\log_{10}(x + \epsilon)$ stabilizes linear baselines and neural estimators.
3. **Repeat Visitors (Entity Overlap):** Many asteroids make multiple close approaches across a multi-year window. Quantify the fraction of `neo_reference_id` entities appearing $\ge 2$ times—this mathematically justifies why **random `KFold` splitting leaks entity identity** and inflates reported accuracy/recall.

---

## 6. Feature Engineering, Orbital Mechanics & Data Leakage Prevention

### 6.1 Domain-Specific Physical Features

1. **Mean & Uncertainty Diameter:**

   $$
   \bar{D} = \frac{D_{\min} + D_{\max}}{2}, \quad \Delta D = D_{\max} - D_{\min}
   $$
2. **Log-Transformed Scale Variables:**

   $$
   x_{\text{log\_d}} = \log_{10}(\bar{D} + 10^{-6}), \quad x_{\text{log\_miss}} = \log_{10}(d_{\text{miss, AU}} + 10^{-6})
   $$
3. **Kinetic Energy Proxy ($E_k$ in Joules & Megatons TNT):**

   $$
   m = 2600 \cdot \frac{4}{3}\pi \left(\frac{\bar{D} \cdot 1000}{2}\right)^3, \quad E_k = \frac{1}{2} m (v_{\text{rel}} \cdot 1000)^2, \quad E_{\text{MT}} = \frac{E_k}{4.184 \times 10^{15}}
   $$
4. **Hazard Proximity Ratio:**

   $$
   R_{\text{prox}} = \frac{v_{\text{rel}}}{d_{\text{miss, lunar}} + 10^{-3}}
   $$

### 6.2 Strict Anti-Leakage Checklist

* **Drop** `sentry_data`, `is_sentry_object`, `nasa_jpl_url`, and `neo_reference_id` from feature matrix $\mathbf{X}$.
* **Isolate `absolute_magnitude_h` & `MOID` in Ablation:** Report metrics for *both* (a) Full Telemetry model and (b) Kinematics-Only model (dropping `MOID`) to prove true generalization.

---

## 7. Reproducibility Protocol, Partitioning (`GroupKFold`) & Resampling

### 7.1 Deterministic Seeding

Enforce deterministic seeds (`seed = 42`) across Python `random`, `numpy`, and gradient boosting libraries (`random_state=42`, `deterministic=True`).

### 7.2 Entity-Aware Cross-Validation (`StratifiedGroupKFold`)

Partition the dataset into $K = 5$ folds using **`StratifiedGroupKFold(n_splits=5)`** grouped by `neo_reference_id` and stratified by `is_potentially_hazardous_asteroid`. This guarantees:

* Every fold preserves the exact positive class ratio ($\approx 6\%\text{–}9\%$).
* **Zero asteroids appear in both training and validation folds**, mirroring real-world deployment on newly discovered, unseen NEOs.

### 7.3 Leakage-Free Imbalance Handling

* **Rule:** Never apply oversampling (`SMOTE`) before splitting! Run resampling strictly inside each CV training fold via `imblearn.pipeline.Pipeline`.
* **Cost-Sensitive Weighting:** Compute positive class weight dynamically per fold:

  $$
  w_{\text{pos}} = \frac{\sum \mathbb{I}(y_i = 0)}{\sum \mathbb{I}(y_i = 1)}
  $$

---

## 8. Modeling Methodology, Ensembles & Asymmetric Loss Formulations

Benchmark a progressive hierarchy of models across the identical 5-fold `StratifiedGroupKFold` splits:

| Tier | Model Family | Preprocessing & Imbalance Strategy | Primary Role |
| :--- | :--- | :--- | :--- |
| **Baseline** | Logistic Regression ($L_2$) | `StandardScaler` + `class_weight="balanced"` | Interpretable linear benchmark |
| **Strong Tabular** | Random Forest Classifier | `class_weight="balanced_subsample"` | Non-linear bagging benchmark |
| **Primary SOTA** | **LightGBM / XGBoost** | `scale_pos_weight = w_pos` + Optuna Bayesian tuning | Highest PR-AUC & Recall efficiency |
| **Ensembling** | Soft-Voting Meta-Ensemble | Calibrated weighted average of LightGBM + XGBoost | Variance reduction near decision boundary |

**Key Hyperparameters Tuned via Optuna (Maximizing PR-AUC / $F_2$):**

* `max_depth` $\in [3, 8]$, `learning_rate` $\in [0.01, 0.1]$, `num_leaves` $\in [15, 63]$
* `min_child_samples` $\in [10, 50]$, `subsample` $\in [0.6, 1.0]$, `colsample_bytree` $\in [0.6, 1.0]$

---

## 9. Recall-Centric Threshold Optimization, Calibration & Explainability (SHAP)

Given calibrated out-of-fold probabilities $\hat{p}_i = P(y_i = 1 \mid \mathbf{x}_i)$, sweep decision thresholds $\tau \in [0.01, 0.99]$ to select $\tau^*$ maximizing the **$F_2$-score** (weighing Recall $2\times$ higher than Precision):

$$
F_\beta = (1 + \beta^2) \cdot \frac{\text{Precision} \cdot \text{Recall}}{(\beta^2 \cdot \text{Precision}) + \text{Recall}}, \quad \beta = 2
$$

Enforce a **hard operational safety constraint**:

$$
\tau^* = \arg\max_{\tau} \; \text{Precision}(\tau) \quad \text{subject to} \quad \text{Recall}(\tau) \ge 0.98
$$

### 9.2 Probability Calibration & ECE

Measure calibration with **Expected Calibration Error (ECE)** across $M = 15$ bins:

$$
\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left|\text{acc}(B_m) - \text{conf}(B_m)\right|
$$

Apply `CalibratedClassifierCV(method='isotonic', cv='prefit')` on the validation fold so predicted probabilities reflect true posterior hazard frequencies.

### 9.3 Explainable AI (SHAP) & False Negative Audit

* Compute **TreeSHAP** values $\phi_j(\mathbf{x})$ for every prediction to verify that physical drivers (smaller `absolute_magnitude_h`, higher `estimated_diameter`, closer `miss_distance`) govern risk scores.
* Export every single **False Negative** into `outputs/false_negative_audit.csv` for manual astrophysical error inspection.

---

## 10. Production-Grade End-to-End Python Implementation

### 10.1 Paginated NASA NeoWs Ingestion Client (`src/ingestion/neows_client.py`)

```python
import os
import json
import time
from datetime import date, timedelta
from typing import List, Dict
import requests
import pandas as pd


class NasaNeoWsClient:
    """
    Idempotent, rate-limit-aware client for NASA NeoWs Neo-Feed API.
    Caches raw 7-day JSON snapshots locally before flattening.
    """
    BASE_URL = "https://api.nasa.gov/neo/rest/v1/feed"

    def __init__(self, api_key: str, cache_dir: str = "./data/raw/neows_feed_snapshots"):
        self.api_key = api_key
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def fetch_date_range(self, start_dt: date, end_dt: date, max_retries: int = 4) -> pd.DataFrame:
        records: List[Dict] = []
        current = start_dt

        while current <= end_dt:
            chunk_end = min(current + timedelta(days=6), end_dt)
            cache_path = os.path.join(self.cache_dir, f"{current}_{chunk_end}.json")

            if os.path.exists(cache_path):
                with open(cache_path, "r") as f:
                    payload = json.load(f)
            else:
                params = {
                    "start_date": current.isoformat(),
                    "end_date": chunk_end.isoformat(),
                    "api_key": self.api_key,
                }
                for attempt in range(max_retries):
                    resp = requests.get(self.BASE_URL, params=params, timeout=30)
                    if resp.status_code == 200:
                        payload = resp.json()
                        with open(cache_path, "w") as f:
                            json.dump(payload, f)
                        break
                    elif resp.status_code == 429:
                        wait = 2 ** (attempt + 2)
                        time.sleep(wait)
                    else:
                        resp.raise_for_status()
                else:
                    raise RuntimeError(f"Failed to fetch window {current}..{chunk_end}")

            records.extend(self._flatten_payload(payload))
            current = chunk_end + timedelta(days=1)

        df = pd.DataFrame(records)
        df = df.drop_duplicates(subset=["neo_reference_id", "close_approach_date"]).reset_index(drop=True)
        return df

    @staticmethod
    def _flatten_payload(payload: Dict) -> List[Dict]:
        rows: List[Dict] = []
        neo_by_date = payload.get("near_earth_objects", {})
        for approach_date, asteroids in neo_by_date.items():
            for neo in asteroids:
                approaches = neo.get("close_approach_data", [])
                if not approaches:
                    continue
                cad = approaches[0]
                if cad.get("orbiting_body") != "Earth":
                    continue
                diam_km = neo.get("estimated_diameter", {}).get("kilometers", {})
                rows.append({
                    "neo_reference_id": str(neo["neo_reference_id"]),
                    "close_approach_date": cad.get("close_approach_date", approach_date),
                    "absolute_magnitude_h": float(neo["absolute_magnitude_h"]),
                    "diam_min_km": float(diam_km.get("estimated_diameter_min", 0.0)),
                    "diam_max_km": float(diam_km.get("estimated_diameter_max", 0.0)),
                    "rel_velocity_kps": float(cad["relative_velocity"]["kilometers_per_second"]),
                    "miss_distance_au": float(cad["miss_distance"]["astronomical"]),
                    "miss_distance_lunar": float(cad["miss_distance"]["lunar"]),
                    "miss_distance_km": float(cad["miss_distance"]["kilometers"]),
                    "is_hazardous": int(bool(neo["is_potentially_hazardous_asteroid"])),
                })
        return rows
```

### 10.2 Physical Feature Engineering (`src/features/orbital_features.py`)

```python
import numpy as np
import pandas as pd

MEAN_ASTEROID_DENSITY_KG_M3 = 2600.0
JOULES_PER_MT_TNT = 4.184e15


def build_physical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs astrophysically grounded features while stripping identifiers
    and preventing target leakage.
    """
    out = df.copy()
    out["diam_mean_km"] = 0.5 * (out["diam_min_km"] + out["diam_max_km"])
    out["diam_spread_km"] = out["diam_max_km"] - out["diam_min_km"]

    # Log-scale stabilization for multi-order-of-magnitude kinematics
    out["log_diam_km"] = np.log10(np.maximum(out["diam_mean_km"], 1e-6))
    out["log_miss_au"] = np.log10(np.maximum(out["miss_distance_au"], 1e-6))
    out["log_miss_km"] = np.log10(np.maximum(out["miss_distance_km"], 1.0))

    # Spherical mass & kinetic energy proxy in Megatons of TNT
    radius_m = (out["diam_mean_km"] * 1000.0) / 2.0
    volume_m3 = (4.0 / 3.0) * np.pi * (radius_m ** 3)
    mass_kg = MEAN_ASTEROID_DENSITY_KG_M3 * volume_m3
    vel_mps = out["rel_velocity_kps"] * 1000.0
    energy_j = 0.5 * mass_kg * (vel_mps ** 2)
    out["log_kinetic_energy_mt"] = np.log10(np.maximum(energy_j / JOULES_PER_MT_TNT, 1e-9))

    # Proximity hazard interaction ratio
    out["velocity_to_lunar_dist"] = out["rel_velocity_kps"] / (out["miss_distance_lunar"] + 1e-3)

    feature_cols = [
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
    ]
    return out[feature_cols]
```

### 10.3 Recall-Optimized Training & Threshold Calibration (`src/models/train.py`)

```python
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    recall_score,
    precision_score,
    fbeta_score,
)
from lightgbm import LGBMClassifier

from src.features.orbital_features import build_physical_features


def find_recall_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_recall: float = 0.98,
) -> float:
    """
    Selects the highest probability threshold achieving at least `min_recall`
    on validation predictions, maximizing precision within that safety constraint.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    valid_idxs = np.where(recalls[:-1] >= min_recall)[0]
    if len(valid_idxs) == 0:
        return 0.05
    best_idx = valid_idxs[np.argmax(precisions[valid_idxs])]
    return float(thresholds[best_idx])


def train_and_evaluate(parquet_path: str, model_out: str = "./outputs/checkpoints/lgbm_asteroid.joblib"):
    df = pd.read_parquet(parquet_path)
    X = build_physical_features(df)
    y = df["is_hazardous"].values.astype(int)
    groups = df["neo_reference_id"].values

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_probs = np.zeros(len(df), dtype=float)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        # Enforce strict entity isolation assertion (core: circuit-breaker)
        assert len(set(groups[tr_idx]).intersection(set(groups[va_idx]))) == 0, "Entity leakage detected!"

        scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        model = LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            scale_pos_weight=scale_pos,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + fold,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        oof_probs[va_idx] = model.predict_proba(X_va)[:, 1]
        print(f"[Fold {fold}] PR-AUC: {average_precision_score(y_va, oof_probs[va_idx]):.4f}")

    tau_star = find_recall_optimal_threshold(y, oof_probs, min_recall=0.98)
    oof_preds = (oof_probs >= tau_star).astype(int)

    final_recall = recall_score(y, oof_preds)
    final_precision = precision_score(y, oof_preds)
    final_f2 = fbeta_score(y, oof_preds, beta=2)
    final_pr_auc = average_precision_score(y, oof_probs)

    print(
        f"\n[OOF RESULTS @ tau*={tau_star:.4f}] "
        f"Recall: {final_recall:.4f} | Precision: {final_precision:.4f} | "
        f"F2-Score: {final_f2:.4f} | PR-AUC: {final_pr_auc:.4f}"
    )

    # Hard circuit breaker
    assert final_recall >= 0.95, f"Recall gate failed: {final_recall:.4f} < 0.95"

    # Train final model on full dataset
    final_scale = (y == 0).sum() / max((y == 1).sum(), 1)
    final_model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        scale_pos_weight=final_scale,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    final_model.fit(X, y)
    joblib.dump({"model": final_model, "threshold": tau_star, "features": list(X.columns)}, model_out)
    print(f"[SAVED] Model bundle exported to {model_out}")
```

---

## 11. Hard Guardrails, Circuit Breakers & Failure-Mode Troubleshooting

| Failure Mode / Guardrail | Symptom | Root Cause | Concrete Technical Fix |
| :--- | :--- | :--- | :--- |
| **Entity Data Leakage** | Suspiciously high PR-AUC ($>0.99$) on random split | Same `neo_reference_id` appears in both train and validation folds | Enforce `StratifiedGroupKFold(groups=neo_reference_id)` with hard `assert` intersection check |
| **Recall Collapse ($\tau = 0.50$)** | High accuracy ($>92\%$) but Recall $<0.70$ | Default threshold penalizes minority class under severe imbalance | Tune $\tau^*$ on PR curve maximizing $F_2$-score subject to $\text{Recall} \ge 0.98$ |
| **NASA API `429 Too Many Requests`** | Ingestion script fails mid-run | Using `DEMO_KEY` or exceeding hourly burst limit | Register free NASA API key, cache raw 7-day JSONs idempotently, use exponential backoff |
| **Non-Earth Flyby Contamination** | Anomalous extreme miss distances distorting scalers | `close_approach_data` includes Mars/Venus approaches | Filter strictly `cad["orbiting_body"] == "Earth"` inside `_flatten_payload` |

---

## 12. Multi-Agent Engineering Workflow via ECC (`affaan-m/everything-claude-code`)

To execute, verify, and ship this repository cleanly using **Everything Claude Code (`affaan-m/everything-claude-code`, documented at `ecc.tools`)**:

```bash
# 1. Clone ECC agent harness
git clone https://github.com/affaan-m/everything-claude-code.git ~/.ecc

# 2. Install rules, agents, skills & hooks inside your project
cd ~/asteroid-threat-classifier
cp -r ~/.ecc/agents ~/.ecc/skills ~/.ecc/commands ~/.ecc/hooks ./.claude/
```

| Project Milestone | ECC Subagent / Command | Automated Deliverable & Error Prevented |
| :--- | :--- | :--- |
| **1. Architecture & Config** | `planner` + `architect` (`/plan`) | Modular separation of API client, feature store, CV trainer, and FastAPI server. |
| **2. Leakage & Threshold TDD** | `tdd-guide` (`/tdd`) | Automated `pytest` suite asserting zero `neo_reference_id` overlap and $\text{Recall} \ge 0.95$. |
| **3. Security & Secret Audit** | `security-reviewer` | Ensures NASA API keys live exclusively in `.env` and never leak into git commits. |
| **4. Scientific Audit** | `code-reviewer` (`/code-review`) | Verifies physical units ($v_{\text{rel}}$, $\bar{D}$, $E_k$), `Earth`-only filtering, and PR-AUC thresholding. |
| **5. Documentation & Resume Proof** | `doc-updater` | Generates final README with PR curves, SHAP summary figures, and verified benchmark metrics. |