# MEMORY.md — Project Knowledge & Core Context

This file captures persistent project knowledge for **Drift Watchdog** so any developer or AI agent can immediately understand the system without re-auditing the entire codebase.

---

## 1. Project Overview

**Drift Watchdog** is a self-monitoring ML system for loan default prediction (`Loan_Default.csv`, target `Status`). It detects data, prediction, and concept drift, triggers episode-based alerts, retrains a challenger model on fresh labelled data, and promotes the challenger to `@champion` only if it passes a paired-bootstrap promotion gate (otherwise rejecting or rolling back).

---

## 2. Active Schema & Data Constraints

- **22 Active Features (`FEATURE_COLUMNS`):**
  - **Numeric (7):** `loan_amount`, `term`, `property_value`, `income`, `Credit_Score`, `LTV`, `dtir1`
  - **Categorical (15):** `loan_limit`, `approv_in_adv`, `loan_type`, `loan_purpose`, `Credit_Worthiness`, `open_credit`, `business_or_commercial`, `Neg_ammortization`, `interest_only`, `occupancy_type`, `total_units`, `credit_type`, `co-applicant_credit_type`, `submission_of_application`, `Region`
- **Excluded Columns:**
  - *Constant / near-constant:* `year`, `construction_type`, `Secured_by`, `Security_Type`
  - *Post-decision / workout leakage:* `rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `lump_sum_payment`
  - *Protected attributes (audit-only in splits):* `Gender`, `age`
- **Validity Constraint:** Complete-case filtering removes ~44.5% of raw defaults (reducing positive rate from `24.64%` to `16.33%` across `124,408` clean rows). The model is only valid for loan applications with complete numeric records.
- **Demo Drift Feature:** `Credit_Score` has near-random single-feature AUC (`0.5029`) and is intentionally retained to demonstrate harmless vs. harmful drift.

---

## 3. Data Splits & Baseline Model

- `data/splits/train.csv` (`60%`): reference + training set.
- `data/splits/val.csv` (`20%`): model selection + prediction-drift reference.
- `data/splits/stream_pool.csv` (`20%`): held-out traffic pool with delayed-label metadata (`label_available_at_idx = stream_request_idx + 500`).
- **Baseline Champion (`v3` XGBoost):** Registered in MLflow (`loan-default-model`, `@champion`), `val_roc_auc = 0.8116`, `val_f1 = 0.4966`, stream pool `ROC-AUC = 0.8012`, `F1 = 0.4859`, decision threshold `PREDICTION_THRESHOLD = 0.5`.

---

## 4. Service Topology (`docker-compose.yml`)

| Service | Port | Purpose |
| :--- | :--- | :--- |
| `postgres` | `5432` | Stores `predictions`, `labels`, `drift_runs`, `feature_drift_scores`, `alerts`, `model_events`. |
| `mlflow` | `5000` | Model registry (`@champion`, `@challenger`) and per-version reference artifacts. |
| `bootstrap` | — | One-shot init registering baseline model & reference artifacts. |
| `api` | `8000` | FastAPI inference (`POST /predict`, `POST /predict_batch`, `POST /reload`, `GET /health`). |
| `monitor` | — | Evidently `0.7.23` scheduled drift & rolling-performance job (`30s` interval). |
| `dashboard` | `8501` | Read-only Streamlit monitoring UI (`dashboard_ro` Postgres role). |
| `simulator` | `8001` | Drift injection (`harmful`, `harmless`, `concept`) & `POST /reset` (`DEMO_MODE` gated). |

---

## 5. Key Thresholds & Guardrails

- **Drift rule (`weighted_0.015_t0.10_M3`):** Wasserstein (numeric & `default_probability`) and Jensen-Shannon (categorical) with per-feature threshold `0.10`, `min_weighted_drift = 0.015`, `K = 1`, `M = 3` consecutive windows.
- **Retrain guards:** `RETRAIN_MIN_LABELLED = 2000`, `RETRAIN_COOLDOWN_REQUESTS = 5000`, `RETRAIN_HOLDOUT_FRAC = 0.3` (group-aware by `LoanID`), `MAX_EPISODE_RETRAIN_ATTEMPTS = 2`.
- **Promotion gate (`training/promote.py`):** Requires `>= 500` holdout rows & `>= 80` positives, `ΔF1 >= 0.02`, 5,000-resample paired-bootstrap 95% lower CI `> 0`, `ΔAUC >= -0.01`, and latency not exceeding both `+25%` and `+5.0 ms`.
- **Concurrency:** Simulator acquires PostgreSQL advisory lock `90210` so `monitor` ticks do not collide with active simulations.
