# Asteroid Threat Classifier

A recall-first classifier for Potentially Hazardous Asteroids (PHAs), built on real NASA/JPL data. The repository contains the full ML pipeline, saved model artifacts, a FastAPI inference service, and a Next.js 14 observatory frontend with a 3D scrollytelling stage, Threat Console and TreeSHAP explanations.

**Model v2 (current):** close-approach telemetry **plus** JPL SBDB orbital elements (Earth MOID, eccentricity, perihelion distance, inclination and derived geometry). The v1 telemetry-only results are archived and shown below for comparison.

---

## 1. Verified v1 vs v2 hold-out results

All numbers come from executed runs on the locked hold-out split (12,548 rows, 750 PHA rows). The split is grouped by `neo_reference_id` with zero asteroid overlap and was read once per model version.

| Hold-out metric | v1 telemetry only (10 features) | v2 + JPL orbital elements (18 features) |
| :--- | ---: | ---: |
| Recall (floor ≥ 0.98) | 0.9867 | **0.9920** |
| F2 score | 0.7508 | **0.9746** |
| PR-AUC | 0.6407 | **0.9958** |
| Precision | 0.3838 | **0.9106** |
| ROC-AUC | 0.9696 | **0.9998** |
| False negatives | 10 of 750 PHAs | **6 of 750 PHAs** |
| False positives | 1188 of 11798 benign rows | **73 of 11798 benign rows** |
| Decision threshold τ* | 0.105505 | **0.160714** |
| Watchlist line (0.5 × τ*) | 0.052752 | **0.080357** |
| ECE (15 bins) | 0.0043 | **0.0015** |
| Brier score | 0.0305 | **0.0014** |
| Calibration | isotonic applied | isotonic applied |

**Winner: v2 XGBoost.** Safety gate criterion: hold-out recall ≥ 0.98 and (PR-AUC > v1 PR-AUC or precision > v1 precision). v2 improved PR-AUC by **+0.3551**, precision by **+0.5268**, F2 by **+0.2238**, and reduced missed PHAs from 10 to **6**.

Archived baseline files: `outputs/reports/v1_baseline_metrics.json` and `outputs/reports/v1_baseline_comparison.json`. v2 metadata: `outputs/reports/v2_upgrade.json`, `models/model_metadata.json`, `models/threshold.json`.

**Why the large jump is real but expected:** PHA status is defined by orbit geometry (MOID ≤ 0.05 AU and H ≤ 22). v1 could see only close-approach telemetry. v2 adds JPL SBDB orbital elements as model inputs, so it can learn that boundary. The label `pha`, identifiers and Sentry flags never enter the feature matrix. MOID and H are legitimate physical inputs, not the target.

Selected estimator: **XGBoost** (`XGBClassifier`, 500 trees, max depth 6, learning rate 0.0281, `scale_pos_weight` per fold). Calibration was applied: out-of-fold validation ECE improved (0.001865 -> 0.001168) and Brier stayed within the 2% tolerance (0.002371 -> 0.002400).

### v2 cross-validation on the train split only (5-fold StratifiedGroupKFold, grouped by `neo_reference_id`)

| Model | Optuna trials | OOF PR-AUC | OOF ROC-AUC | OOF Recall | OOF Precision | OOF F2 | OOF FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_regression | — | 0.9357 | 0.9953 | 0.9802 | 0.6569 | 0.8924 | 69 |
| random_forest | — | 0.9938 | 0.9984 | 0.9891 | 0.9877 | 0.9888 | 38 |
| xgboost (selected) | 12 | 0.9963 | 0.9992 | 0.9888 | 0.9770 | 0.9864 | 39 |
| lightgbm | 12 | 0.9966 | 0.9995 | 0.9885 | 0.9877 | 0.9883 | 40 |

Optuna TPE tuned XGBoost and LightGBM on mean grouped-CV PR-AUC (12 trials each, train split only). Model selection used validation PR-AUC with the recall floor met and F2 as tie-break. TreeSHAP additivity error: `4.934e-07`; base value `0.4139` (log-odds).

Top global TreeSHAP drivers (hold-out rows, mean |SHAP|):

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

### Feature set (18 features)

- **Close-approach telemetry (v1, 10):** `absolute_magnitude_h`, `diam_mean_km`, `diam_spread_km`, `log_diam_km`, `rel_velocity_kps`, `miss_distance_au`, `log_miss_au`, `log_miss_km`, `log_kinetic_energy_mt`, `velocity_to_lunar_dist`.
- **JPL SBDB orbital inputs (4, optional at the API):** `moid_au`, `eccentricity`, `perihelion_au`, `inclination_deg`.
- **Derived orbital geometry (4):** `log_moid_au`, `semi_major_axis_au = q / (1 - e)`, `aphelion_au = a * (1 + e)`, `orbital_period_y = sqrt(a^3)`.
- **Optional-field imputation:** when an API caller omits orbital fields, the service fills them with training medians saved in `models/threshold.json` (`moid_au` 0.0227, `eccentricity` 0.3378, `perihelion_au` 0.8620, `inclination_deg` 7.56). Old four-field payloads remain valid.

Dataset: **83,620** Earth close-approach rows from **36,996** unique asteroids (2000-01-01 to 2026-12-30); **4,981** PHA rows (5.96%). Splits by `neo_reference_id`: train 58,527 rows / 25,886 asteroids, validation 12,545 / 5,586, hold-out test 12,548 / 5,524. Zero overlap asserted by SHA-256 digest.

---

## 2. Frontend: humane editorial redesign

The 4-act scrollytelling flow, sticky panels, 3D Earth/MOID ring/NEO swarm/scanner plane, Threat Console drawer, TreeSHAP chart and Model Card modal are preserved. The visual language moved from neon cyberpunk to a calm observatory / science-journal aesthetic:

- **Typography:** Space Grotesk for display headings with relaxed tracking, Instrument Serif italic accents, Inter for body prose (line-height 1.68, max 54–62ch), IBM Plex Mono only for numbers, coordinates, paths and SHAP values.
- **Palette:** twilight slate background `#0b0f17`; elevated glass `rgba(17,23,34,0.72)`; hairline border `rgba(226,232,240,0.11)`; soft ink `#edf0f5` / `#a3aec2` / `#6e7b91`; sage-emerald `#34d399`/`#6ee7b7`; sky-ice `#7dd3fc`; ochre-amber `#fbbf24`; terracotta-coral `#f87171`/`#e05252`.
- **Craft:** CRT scanlines and L-bracket chrome removed; clean 12–16px rounded cards and a 0.025 film-grain overlay. Copy rewritten into plain scientific language; exact API tier strings remain in subtle mono badges.
- **3D stage:** background, fog, lights, Fresnel Earth limb, MOID boundary, swarm and scanner recolored to the twilight palette. Selective HDR bloom reduced to `intensity={0.45}` with `luminanceThreshold={1.0}`. Chromatic aberration stays disabled on low-power devices; DPR capped at 1.5 and instances at 0.35x there.
- **v2 data in the console:** fallback metrics synced from the verified v2 run; four optional orbital sliders (MOID, eccentricity, perihelion, inclination) added; all 18 SHAP rows rendered; `threshold_used` stays dynamic from `GET /model/metrics`; offline banner and `[SIMULATED_TELEMETRY]` fallback remain.
- **No per-frame React state:** `sceneStore.ts` still receives scroll/pointer values outside React and canvas components read them in `useFrame` with pre-allocated math objects.

---

## 3. Repository layout

```text
configs/config.yaml            Central config: seed, paths, feature list, CV, tuning, thresholds
data/raw/                      Cached NASA responses (git-ignored)
data/processed/                Cleaned feature table and flat tables (git-ignored)
data/splits/                   Grouped split IDs + manifest (git-ignored; recreated by pipeline)
models/                        best_model, preprocessor, calibrator, threshold, SHAP explainer, metadata
outputs/figures/               PR/ROC/confusion/calibration/SHAP figures (300 DPI)
outputs/reports/               evaluation_metrics.json, evaluation_report.md, v1 baselines,
                               v2_upgrade.json, model_comparison.json, SHAP JSON, EDA
src/ingest_neows.py            NeoWs + JPL CAD/SBDB ingestion (orbital elements), cache, retries
src/features.py                schema gate, telemetry + orbital feature engineering, EDA
src/split_data.py              grouped stratified holdout + overlap assertions
src/train.py                   Optuna, grouped CV, calibration, v2 safety gate, locked test
src/evaluate.py                metrics, threshold tuning, calibration math, plots, reports
src/explain.py                 global + local TreeSHAP, explainer bundle
src/api/                       FastAPI app, schemas, CORS_ORIGINS env support
tests/                         pytest suite (81 tests)
frontend/                      Next.js 14 observatory UI (App Router, TypeScript, Tailwind)
frontend/vercel.json           Vercel framework + security headers configuration
frontend/.env.example          NEXT_PUBLIC_API_URL + NEXT_PUBLIC_REPO_URL template
render.yaml                    Render web service blueprint for FastAPI
```

---

## 4. Local setup and run (Windows 11 / PowerShell)

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier"
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env      # optional: add NASA_API_KEY from https://api.nasa.gov/
```

### Terminal 1 — FastAPI inference service (port 8000)

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier"
.\.venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Next.js observatory UI (port 3000)

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier\frontend"
npm install
npm run dev
```

Open `http://127.0.0.1:3000`. `frontend/.env.local` (git-ignored) sets the local API URL. Stop `npm run dev` before `npm run build` so `.next` chunks do not collide.

### Retrain v2 from cached raw data (optional)

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.ingest_neows jpl          # cached under data/raw/jpl/; rebuilds flat table with orbital fields
python -m src.features --source jpl_cad
python -m src.split_data
python -m src.train                     # ~13 min with Optuna tuning; gate compares against v1 baseline
python -m src.evaluate
python -m src.explain
python -m pytest -q
```

`src.train` exits with code `1` if validation recall is below 0.95, code `2` if inputs are missing, and code `3` if the v2 safety gate rejects the candidate (v1 artifacts stay untouched).

---

## 5. FastAPI contract

Base URL locally: `http://127.0.0.1:8000`. CORS reads `CORS_ORIGINS` from the environment (comma-separated list; whitespace and trailing slashes stripped); default is `http://localhost:3000,http://127.0.0.1:3000`. `CORS_ORIGIN_REGEX` defaults to `^https://.*\.vercel\.app$`, so production and preview Vercel URLs work without editing Render environment variables. Set it to an empty value to disable the regex. The frontend strips trailing slashes from `NEXT_PUBLIC_API_URL`. Remote requests wait up to 60s for a Render free-tier cold start; localhost requests stay at 5s.

### `POST /predict`

Four telemetry fields are required. Four orbital fields are optional; omitted or `null` values use training medians.

```json
{
  "absolute_magnitude_h": 20.4,
  "diameter_mean_m": 280.0,
  "rel_vel_kps": 18.5,
  "miss_dist_au": 0.032,
  "moid_au": 0.018,
  "eccentricity": 0.51,
  "perihelion_au": 0.82,
  "inclination_deg": 9.4
}
```

Bounds: `absolute_magnitude_h` 10–35; `diameter_mean_m` (0, 1e6]; `rel_vel_kps` (0, 100]; `miss_dist_au` [1e-6, 1]; `moid_au` [0, 5]; `eccentricity` [0, 1); `perihelion_au` (0, 20]; `inclination_deg` [0, 180]. Extra fields, missing required fields, non-finite values and out-of-range values return `422`.

The response keeps both frontend keys (`probability`, `isHazardous`, `tier`, `topDrivers`) and snake_case keys (`hazard_probability`, `risk_tier`, `threshold_used`, `watchlist_threshold`, `model_name`, `calibrated`, `top_shap_contributors`). Tier labels remain `TIER 1 // ESCALATE`, `TIER 2 // ENRICH`, `TIER 3 // BENIGN`.

| Method | Path | Purpose |
| :--- | :--- | :--- |
| GET | `/health` | status, model loaded, model name/class, calibrated flag, threshold, watchlist threshold, version |
| GET | `/model/metrics` | verified hold-out metrics, calibration, dataset, CV summary, SHAP summary, feature list, orbital medians |
| POST | `/predict` | one asteroid, live prediction with top drivers |
| POST | `/predict/batch` | 1–500 items |
| POST | `/explain` | probability + all 18 feature attributions + base value |

PowerShell smoke test (local):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/model/metrics
$body = @{ absolute_magnitude_h = 20.4; diameter_mean_m = 280.0; rel_vel_kps = 18.5; miss_dist_au = 0.032; moid_au = 0.018; eccentricity = 0.51; perihelion_au = 0.82; inclination_deg = 9.4 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/explain -ContentType "application/json" -Body $body
```

---

## 6. Tests

`python -m pytest -q` -> **83 passed** (ingestion, features/splits, model/threshold, API including optional orbital fields, median imputation, malformed-payload `422` cases, `CORS_ORIGINS` trailing-slash handling, `*.vercel.app` preview preflight and `CORS_ORIGIN_REGEX` env override).

Frontend checks inside `frontend/`: `npm run typecheck` (0 errors) and `npm run build` (exit 0). No ESLint configuration is present in the project, so `npm run lint` is not configured.

---

## 7. Deployment guide (GitHub + Render + Vercel)

### Step 1 — push the repository to GitHub

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier"
git init -b main
git add .
git commit -m "v2 orbital model, humane observatory frontend, Render + Vercel configs"
git branch -M main
git remote add origin https://github.com/barnorris05-bond/asteroid-threat-classifier.git
git push -u origin main
```

Only needed files are committed: `models/` is tracked so Render can load the trained model on cold start; `.env`, `frontend/.env.local`, `.venv/`, `data/raw|processed|splits`, `frontend/node_modules/`, `frontend/.next/` and logs are ignored.

### Step 2 — deploy FastAPI on Render

1. In Render: **New → Blueprint**, connect the GitHub repository. Render reads `render.yaml`.
2. Service: `asteroid-threat-classifier-api` (Python, free plan, region Oregon).
3. When prompted for `CORS_ORIGINS`, enter the Vercel URL(s), comma-separated. For the first deploy you can use:
   `http://localhost:3000,http://127.0.0.1:3000` and add the Vercel URL after Step 3.
4. `PYTHON_VERSION=3.13.15` is set by the blueprint. Build command: `pip install -r requirements.txt`; start command: `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`.
5. Wait for `/health` to return `status: ok`; copy the service URL, e.g. `https://asteroid-threat-classifier-api.onrender.com`.
6. `CORS_ORIGIN_REGEX` (default `^https://.*\.vercel\.app$`) permits all Vercel production and preview hostnames. `CORS_ORIGINS` only needs custom non-Vercel domains plus localhost; for the first deploy use `http://localhost:3000,http://127.0.0.1:3000`.

### Step 3 — deploy Next.js on Vercel

Dashboard path: **Add New → Project → Import GitHub repository → Root Directory = `frontend`** → Framework `Next.js` → Environment Variables (Production and Preview):

- `NEXT_PUBLIC_API_URL` = `https://your-render-backend.onrender.com`
- `NEXT_PUBLIC_REPO_URL` = `https://github.com/barnorris05-bond/asteroid-threat-classifier`

CLI path (from the `frontend` directory; `vercel.json` adds `X-Content-Type-Options: nosniff` and `Referrer-Policy: strict-origin-when-cross-origin`):

```powershell
cd "C:\Users\Norris\OneDrive\Asteroid Threat Classifier\frontend"
npx vercel@latest login
npx vercel@latest link
npx vercel@latest env add NEXT_PUBLIC_API_URL production
# paste https://asteroid-threat-classifier-api.onrender.com
npx vercel@latest env add NEXT_PUBLIC_REPO_URL production
# paste https://github.com/barnorris05-bond/asteroid-threat-classifier
npx vercel@latest --prod
```

If you deploy from the repository root instead, set **Root Directory = `frontend`** in Vercel project settings. The default `CORS_ORIGIN_REGEX` already permits the resulting `*.vercel.app` URL; no Render CORS edit is needed for Vercel previews.

### Step 4 — post-deploy smoke test

```powershell
$api = "https://your-render-backend.onrender.com"
Invoke-RestMethod "$api/health"
$metrics = Invoke-RestMethod "$api/model/metrics"
$metrics.threshold; $metrics.test.recall; $metrics.test.pr_auc
$body = @{ absolute_magnitude_h = 20.4; diameter_mean_m = 280.0; rel_vel_kps = 18.5; miss_dist_au = 0.032; moid_au = 0.018; eccentricity = 0.51; perihelion_au = 0.82; inclination_deg = 9.4 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$api/predict" -ContentType "application/json" -Body $body
```

Or with curl:

```bash
curl -s https://your-render-backend.onrender.com/health
curl -s https://your-render-backend.onrender.com/model/metrics
```

Open the live Vercel URL. The navbar must show **Live model**, the metrics must match the values in this README, and the Threat Console must return live `/predict` and `/explain` results. If the Render service is asleep, the first request may take up to a minute on the free plan; the UI shows the locked fallback until the API answers.

---

## 8. Guardrails and security

- **Zero leakage:** grouped splits by `neo_reference_id` with digest checks; imputers/scalers fit inside folds; no SMOTE; no identifiers, `pha` flag or Sentry fields in the features; hold-out test evaluated once per version.
- **Real numbers only:** every metric, figure and SHAP value in the UI and README comes from executed runs on the real JPL CAD+SBDB data cached under `data/raw/jpl/`.
- **Recall first:** threshold tuned on validation for recall ≥ 0.98 while maximizing F2; training aborts below 0.95 validation recall.
- **Secrets:** `.env` and `frontend/.env.local` are git-ignored; `.env.example` files contain placeholders only; no API keys or tokens are committed. Raw data and virtual environments are git-ignored; models stay tracked for serving.

