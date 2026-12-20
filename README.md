# Asteroid Threat Classifier

[![Live Observatory](https://img.shields.io/badge/Live_Observatory-Vercel-0b0f17?style=flat-square&logo=vercel&logoColor=white)](https://asteroid-threat-classifier.vercel.app)
[![Threat Console](https://img.shields.io/badge/Threat_Console-%2Fconsole-7dd3fc?style=flat-square)](https://asteroid-threat-classifier.vercel.app/console)
[![FastAPI Swagger](https://img.shields.io/badge/FastAPI_Docs-Render-34d399?style=flat-square&logo=fastapi&logoColor=white)](https://asteroid-threat-classifier-api.onrender.com/docs)
[![Pytest](https://img.shields.io/badge/pytest-84_passed-34d399?style=flat-square)](./tests)
[![Stack](https://img.shields.io/badge/Stack-Next.js_14_%7C_XGBoost_%7C_TreeSHAP-111722?style=flat-square)](#-architecture)

A recall-first classifier for **Potentially Hazardous Asteroids (PHAs)** trained on **83,620** real NASA/JPL close-approach records (**36,996** unique asteroids, 2000–2026). The repository includes the complete leak-free Python ML pipeline, locked model artifacts, a FastAPI inference service with TreeSHAP explanations, and a Next.js 14 observatory UI with a scroll-linked 3D orbital stage (`/`) and dedicated live inference portal (`/console`).

- **Live Observatory Landing Page:** [https://asteroid-threat-classifier.vercel.app](https://asteroid-threat-classifier.vercel.app)
- **Live Threat Console Portal:** [https://asteroid-threat-classifier.vercel.app/console](https://asteroid-threat-classifier.vercel.app/console)
- **Live FastAPI Swagger Docs:** [https://asteroid-threat-classifier-api.onrender.com/docs](https://asteroid-threat-classifier-api.onrender.com/docs)

---

## 1. Architecture

```text
+----------------------------------+
|  NASA / JPL CNEOS CAD + SBDB     |  83,620 Earth close approaches (2000-2026)
|  src/ingest_neows.py             |  36,996 unique asteroids · 4,981 PHA rows (5.96%)
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  Leak-Free ML Pipeline           |  18 physical + orbital geometry features
|  src/features.py · split_data.py |  StratifiedGroupKFold (grouped by neo_reference_id)
|  src/train.py · evaluate.py      |  Optuna XGBoost + Isotonic Calibration + TreeSHAP
+----------------+-----------------+
                 |
                 v
+----------------------------------+
|  FastAPI Service (Render)        |  /health · /model/metrics · /predict · /predict/batch · /explain
|  src/api/main.py · schemas.py    |  Recall-first decision threshold tau* = 0.1607
+----------------+-----------------+
                 |
                 v  Same-origin rewrite: /api/backend/* -> Render (zero browser CORS)
+----------------------------------+
|  Next.js 14 Proxy (Vercel)       |  frontend/next.config.mjs + frontend/src/utils/api.ts
|  60s cold-start timeout + retry  |  Falls back transparently to [SIMULATED_TELEMETRY] if offline
+----------------+-----------------+
                 |
        +--------+--------+
        |                 |
        v                 v
+---------------+ +--------------------+
| 3D Stage (/)  | | Threat Console     |
| Three.js/R3F  | | (/console)         |
| 4-act story   | | Live sliders+SHAP  |
+---------------+ +--------------------+
```

---

## 2. Verified v1 vs. v2 Hold-Out Results

All metrics come from executed runs on the locked hold-out split (**12,548** rows, **750** PHA rows), grouped by `neo_reference_id` with zero asteroid overlap and evaluated once per model version.

| Hold-out Metric | v1 Telemetry Only (10 features) | v2 + JPL Orbital Elements (18 features) |
| :--- | ---: | ---: |
| **Recall** (floor >= 0.98) | 0.9867 | **0.9920** (99.20%) |
| **Missed PHAs** (of 750) | 10 | **6** |
| **Precision** | 0.3838 | **0.9106** (91.06%) |
| **F2 Score** (beta = 2) | 0.7508 | **0.9746** |
| **PR-AUC** | 0.6407 | **0.9958** |
| **ROC-AUC** | 0.9696 | **0.9998** |
| **False Positives** (of 11,798) | 1,188 | **73** |
| **ECE** (15 bins) | 0.0043 | **0.0015** |
| **Brier Score** | 0.0305 | **0.0014** |
| **Decision Threshold** (`tau*`) | 0.1055 | **0.1607** |
| **Watchlist Line** (`0.5 * tau*`) | 0.0528 | **0.0804** |
| **Calibration** | Isotonic applied | Isotonic applied |

**Why v2 beats v1:** PHA status is physically governed by orbit geometry (`MOID <= 0.05 AU` and `H <= 22`). Model v1 only observed close-approach telemetry; v2 adds JPL SBDB orbital elements (`moid_au`, `eccentricity`, `perihelion_au`, `inclination_deg`, and 4 derived Keplerian features) without ever exposing the `pha` label, identifiers, or Sentry flags. When an API caller omits orbital fields, `models/threshold.json` imputes training medians (`moid_au` 0.0227, `eccentricity` 0.3378, `perihelion_au` 0.8620, `inclination_deg` 7.56).

### Grouped 5-Fold Cross-Validation (Train Split Only, 58,527 Rows)

| Model | Optuna Trials | OOF PR-AUC | OOF ROC-AUC | OOF Recall | OOF Precision | OOF F2 | OOF FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | — | 0.9357 | 0.9953 | 0.9802 | 0.6569 | 0.8924 | 69 |
| `random_forest` | — | 0.9938 | 0.9984 | 0.9891 | 0.9877 | 0.9888 | 38 |
| **`xgboost` (selected)** | 12 | 0.9963 | 0.9992 | 0.9888 | 0.9770 | 0.9864 | 39 |
| `lightgbm` | 12 | 0.9966 | 0.9995 | 0.9885 | 0.9877 | 0.9883 | 40 |

Selected estimator: **XGBoost** (`XGBClassifier`, 500 trees, max depth 6, learning rate 0.0281). Out-of-fold isotonic calibration reduced validation ECE from `0.001865` to `0.001168`. TreeSHAP additivity max error: `4.934e-07`; base value `0.4139` (log-odds).

---

## 3. Key Engineering Highlights

- **Zero-Leakage Grouped Splits:** `StratifiedGroupKFold` and hold-out partitioning are grouped strictly by `neo_reference_id` and verified with SHA-256 overlap assertions in `src/split_data.py` so the same asteroid never appears in both train and test splits.
- **Recall-First Threshold Optimization:** Threshold tuning maximizes $F_2$ ($\beta = 2$) subject to validation recall $\ge 0.98$ (with an automated circuit breaker below `0.95`), locking `tau* = 0.1607` (`watchlist_threshold = 0.0804`).
- **Same-Origin Next.js Rewrite Proxy:** `frontend/next.config.mjs` proxies `/api/backend/:path*` to the Render FastAPI service, and `frontend/src/utils/api.ts` routes all non-localhost browser requests through `/api/backend`, eliminating cross-origin preflight failures across production and preview Vercel deployments.
- **Cold-Start Resilience & Transparent Fallback:** Remote requests allow a `60s` timeout with bounded retries on `502`/`503`/`504` responses while `/health` wakes a sleeping Render instance. If the API is unreachable, `/console` falls back to an explicitly labelled `[SIMULATED_TELEMETRY]` physics heuristic rather than failing silently.
- **Performance-Tiered 3D Observatory (`/`):** Scroll-linked React Three Fiber / Three.js stage stores scroll and pointer state outside React (`src/state/sceneStore.ts`) for zero per-frame React re-renders, while `frontend/src/app/console/page.tsx` keeps interactive inference lightweight on its own dedicated route.

---

## 4. Repository Layout

```text
configs/config.yaml            Central config: seed, paths, 18-feature list, CV, tuning, thresholds
src/ingest_neows.py            NASA NeoWs + JPL CAD/SBDB ingestion, caching, retries
src/features.py                Schema gate, telemetry + orbital feature engineering, EDA
src/split_data.py              Grouped stratified hold-out + SHA-256 overlap assertions
src/train.py                   Optuna tuning, grouped CV, isotonic calibration, v2 safety gate
src/evaluate.py                Metrics, threshold tuning, calibration, 300-DPI plots, reports
src/explain.py                 Global + local TreeSHAP attributions and explainer bundle
src/api/                       FastAPI app, strict Pydantic v2 schemas, CORS configuration
models/                        Saved XGBoost pipeline, calibrator, threshold, TreeSHAP explainer
outputs/                       Evaluation reports, v1/v2 comparisons, figures, miss audit
tests/                         pytest suite (84 passing tests)
frontend/                      Next.js 14 App Router UI, 3D stage (/), Threat Console (/console)
frontend/next.config.mjs       Same-origin /api/backend/* rewrite proxy to Render
frontend/vercel.json           Vercel framework + security headers configuration
render.yaml                    Render web service blueprint for FastAPI
SHOWCASE.md                    Ready-to-post LinkedIn & portfolio summary copy
```

---

## 5. Local Setup & Verification (PowerShell)

### Backend Setup & Tests

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier"
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env      # optional: add NASA_API_KEY from https://api.nasa.gov/

# Run backend & pipeline test suite (84 tests)
.\.venv\Scripts\python.exe -m pytest -q

# Start local FastAPI inference service (port 8000)
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### Frontend Setup & Build

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier\frontend"
npm install
npm run dev                      # local UI at http://127.0.0.1:3000

# Stop npm run dev before building production output
npm run typecheck
npm run build
```

---

## 6. FastAPI Contract

When deployed on Vercel, browser clients call `/api/backend/*`, which rewrites server-side to FastAPI. Locally, `http://127.0.0.1:8000` is used directly.

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, model loaded flag, active model class, calibration flag, thresholds |
| `GET` | `/model/metrics` | Verified hold-out metrics, calibration stats, dataset summary, CV table, global SHAP |
| `POST` | `/predict` | Single-asteroid prediction (`probability`, `isHazardous`, `risk_tier`, `topDrivers`) |
| `POST` | `/predict/batch` | Batch scoring for 1–500 telemetry items |
| `POST` | `/explain` | Calibrated probability + all 18 signed TreeSHAP feature contributions |

---

## 7. Deployment Notes & Free Render Keep-Alive

- **Render Service (`render.yaml`):** Free-tier Python web service running `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT` with `healthCheckPath: /health`.
- **Vercel Frontend (`frontend/`):** Set **Root Directory = `frontend`**. Set `NEXT_PUBLIC_REPO_URL` (optional). `BACKEND_API_URL` defaults to `https://asteroid-threat-classifier-api.onrender.com` in `frontend/next.config.mjs`.
- **Free Keep-Alive Guide (No Paid Services):** Render free instances spin down after 15 minutes of inactivity, causing a ~30–60s cold start on the next request. To keep the API warm for free:
  1. Create a free monitor in **UptimeRobot** (or any free HTTP cron monitor such as cron-job.org / GitHub Actions scheduled workflow).
  2. Configure an **HTTP(S) GET** check targeting `https://asteroid-threat-classifier-api.onrender.com/health` every **14 minutes** (under Render's 15-minute idle window).
  3. Confirm the monitor expects HTTP `200` and `"status":"ok"` so cold starts are avoided without upgrading to a paid instance.

---

## 8. Research Disclaimer

This project is an **independent educational and research screening prototype** built on public NASA/JPL CNEOS close-approach and SBDB orbital datasets. It is **not** an operational NASA, JPL, or ESA planetary defense warning system and must not be used for real-world impact risk decisions.
