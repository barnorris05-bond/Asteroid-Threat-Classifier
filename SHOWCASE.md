# Asteroid Threat Classifier — Portfolio & LinkedIn Showcase

## 1. LinkedIn Post Draft

Most imbalanced classification tutorials chase accuracy and ignore data leakage. For planetary defense, a false positive costs an analyst review—a false negative misses a Potentially Hazardous Asteroid (PHA).

I built and deployed **Asteroid Threat Classifier**, an end-to-end ML & WebGL observatory trained on **83,620** real NASA/JPL close approaches (**36,996** unique asteroids, 2000–2026).

Key engineering decisions and verified hold-out results:
- **Zero-leakage grouped evaluation:** Partitioned all splits with `StratifiedGroupKFold` grouped by `neo_reference_id` + SHA-256 overlap checks so the same asteroid never spans train and test.
- **Physical orbital features (v1 -> v2):** Adding JPL SBDB orbital geometry (Earth MOID, eccentricity, perihelion, inclination) lifted hold-out **PR-AUC from `0.6407` to `0.9958`** and **Precision from `38.38%` to `91.06%`**, while cutting false positives from `1,188` to `73` and holding **Recall at `99.20%`** (only 6 missed PHAs of 750).
- **Calibrated probabilities & TreeSHAP:** Applied out-of-fold isotonic calibration (`ECE = 0.0015`) and recall-first $F_2$ thresholding (`τ* = 0.1607`), paired with exact per-feature log-odds TreeSHAP explanations via FastAPI.
- **Production full-stack architecture:** Deployed FastAPI on Render behind a same-origin Next.js 14 rewrite proxy (`/api/backend/*`) on Vercel—eliminating browser CORS preflight failures across production and preview URLs while preserving a transparent offline heuristic fallback.

Explore the 3D observatory and test live inference on the Threat Console:
- Observatory: https://asteroid-threat-classifier.vercel.app
- Threat Console: https://asteroid-threat-classifier.vercel.app/console
- API Docs: https://asteroid-threat-classifier-api.onrender.com/docs

#MachineLearning #MLOps #XGBoost #ExplainableAI #FastAPI #NextJS #DataScience #NASA

---

## 2. Two-Line Portfolio Card Summary

**Asteroid Threat Classifier** — Recall-first Potentially Hazardous Asteroid (PHA) screening system trained on 83,620 NASA/JPL close approaches (`99.20%` recall, `0.9958` PR-AUC, `0.0015` ECE) using grouped cross-validation, isotonic calibration, and TreeSHAP. Served via FastAPI on Render through a same-origin Next.js 14 proxy powering a 3D Three.js observatory and live inference console on Vercel.

---

## 3. Resume Bullet Points

- Engineered an end-to-end **Potentially Hazardous Asteroid (PHA)** ML pipeline on **83,620** NASA/JPL close-approach records (**36,996** unique asteroids) using `StratifiedGroupKFold` by `neo_reference_id` with SHA-256 zero-overlap verification.
- Upgraded feature engineering with JPL SBDB orbital geometry (18 physical and Keplerian features), improving hold-out **PR-AUC from 0.6407 to 0.9958**, **Precision from 38.38% to 91.06%**, and **F2 score to 0.9746** while maintaining **99.20% recall** (`6/750` missed PHAs) and **0.0015 ECE** via isotonic calibration.
- Built and deployed a **FastAPI** inference and **TreeSHAP** explainability service on Render backed by **84** passing `pytest` integration/contract tests, plus a **Next.js 14 + Three.js** observatory and dedicated `/console` portal on Vercel.
- Eliminated browser CORS preflight failures across Vercel production and preview deployments by implementing a same-origin Next.js `/api/backend/*` rewrite proxy with 60s cold-start timeout handling, bounded retries, and a transparent simulated fallback mode.
