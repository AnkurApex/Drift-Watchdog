# Drift Watchdog

A self-monitoring ML system for loan default prediction (`Loan_Default.csv`) that detects data, prediction, and concept drift, triggers episode-based alerts, retrains challenger models on fresh labelled data, and promotes a new model only if it beats the current `@champion` on a paired-bootstrap gate—otherwise rejecting or rolling back.

## Key Highlights

| Area | Verified Result |
| :--- | :--- |
| **Baseline Model (`v3` XGBoost)** | `0.8012` ROC-AUC / `0.4859` F1 on held-out `stream_pool.csv` (`0.8116` val AUC, 22 audited features) |
| **Serving Throughput & Latency** | `101.68 req/s` (`140 ms` p95) with async DB logging; `119.79 req/s` (`120 ms` p95) inference-only (`0%` errors) |
| **Drift Detection (`weighted_0.015_t0.10_M3`)** | `0/480` false alarms on stable traffic, `0/2` missed actionable shifts, `1,500`-req median detection delay |
| **Promotion Gate & Recovery** | `2.0%` (`2/100`) false promotions on stable data; `100%` (`30/30`) on harmful drift; recovers rolling AUC `0.6204 -> 0.7357` |
| **End-to-End Simulator & Tests** | `5/5` harmful-drift runs promoted in `20.7s–42.2s`; `54/54` unit + live Docker integration tests passing |

## Architecture

```mermaid
flowchart LR
    Traffic["Stream / Simulator (:8001)"] -->|POST /predict| API["FastAPI (:8000)"]
    API -->|non-fatal log| PG[("PostgreSQL (:5432)")]
    API -->|loads @champion| MLflow[("MLflow Registry (:5000)")]
    PG -->|unprocessed windows| Monitor["Evidently Monitor"]
    Monitor -->|episode alert| TG["Telegram"]
    Monitor -->|guarded retrain + bootstrap gate| MLflow
    Monitor -->|X-Admin-Token POST /reload| API
    PG -.->|dashboard_ro SELECT| Dash["Streamlit Dashboard (:8501)"]
```

## Quickstart

1. **Download the dataset (not tracked in git):**
   Download `Loan_Default.csv` (`148,670` rows, target `Status`) from Kaggle (Loan Default dataset) and place it in the repository root (`./Loan_Default.csv`).
2. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
3. **Build and start all services** (`bootstrap` automatically splits data and registers the baseline model if MLflow is empty):
   ```powershell
   docker compose up -d --build
   ```
4. **Open the interfaces:**
   - **Streamlit Dashboard:** `http://localhost:8501` (live metrics, Evidently reports, and interactive drift simulator controls)
   - **FastAPI Docs & Health:** `http://localhost:8000/docs` and `http://localhost:8000/health`
   - **MLflow UI:** `http://localhost:5000`
   - **Simulator API:** `http://localhost:8001`
5. **Run lint and tests:**
   ```powershell
   ruff check .
   pytest -m "not integration" -v        # fast unit tests (47 tests)
   $env:RUN_INTEGRATION="1"; pytest -v   # full unit + live Docker suite (54 tests)
   ```

## Repository Structure

```text
drift-watchdog/
  app/                # FastAPI service, schemas, model loader (Phase 2)
  monitor/            # Evidently jobs, threshold rules, alerting (Phases 4-6)
  training/           # Data splitting, training, evaluation, promotion, rollback (Phases 1, 6, 7)
  simulator/          # Drift injection and stream replay (Phase 9)
  dashboard/          # Streamlit app (Phase 8)
  db/                 # PostgreSQL schema and migrations (Phase 3)
  tests/              # Unit tests, drift-rule tests, API tests
  benchmarks/         # Locust load tests & mode comparison runner (Phase 10)
  docker-compose.yml  # Local stack orchestration
  .github/workflows/  # CI/CD workflows
  requirements.txt    # Pinned Python dependencies
```

## Phase 1: Baseline

- **Dataset:** `Loan_Default.csv` (148,670 raw rows; target `Status`).
- **Features (22 active features — 7 numeric, 15 categorical; reduced from 25 after the pre-Phase 2 audit below):**
  - Numeric (7): `loan_amount`, `term`, `property_value`, `income`, `Credit_Score`, `LTV`, `dtir1`
  - Categorical (15): `loan_limit`, `approv_in_adv`, `loan_type`, `loan_purpose`, `Credit_Worthiness`, `open_credit`, `business_or_commercial`, `Neg_ammortization`, `interest_only`, `occupancy_type`, `total_units`, `credit_type`, `co-applicant_credit_type`, `submission_of_application`, `Region`
- **Decision threshold (`PREDICTION_THRESHOLD = 0.5` in `training/config.py`):**
  - Binary predictions (`0` / `1`) use a fixed `0.5` probability threshold (`prob >= 0.5`, e.g., `0.31` -> `0`) across training, validation F1 evaluation, and live serving so Phase 7 champion-vs-challenger F1 comparisons remain consistent.
- **Three-way split (`training/split_data.py`):**
  - `data/splits/train.csv` (60%): reference + training set
  - `data/splits/val.csv` (20%): model selection / validation set
  - `data/splits/stream_pool.csv` (20%): held-out traffic pool with true labels retained and delayed-label metadata (`label_available_at_idx = stream_request_idx + 500`)
- **Models & MLflow Tracking (`training/train_baseline.py`):**
  - Compares Logistic Regression, Random Forest, and XGBoost pipelines in MLflow (`sqlite:///mlflow.db`)
  - Logs hyperparameters, F1, ROC-AUC, accuracy, precision, recall, and aggregated raw feature importances
  - Registers versions under `loan-default-model` and sets the `champion` alias via `MlflowClient.set_registered_model_alias`
  - **Champion (`v3` XGBoost, retrained on the audited 22-feature schema):** `val_roc_auc = 0.8116` (`val_f1 = 0.4966`), and **`0.8012` (~`0.80`) ROC-AUC / `0.4859` F1** on the held-out `stream_pool.csv` (`0` duplicate feature rows shared with `train`; the earlier `0.8238` AUC was from the initial pre-audit 28-feature run before dropping leakage/constant/sensitive columns).

## Data Audit, Selection Bias & Limitations

1. **Selection bias from complete-case filtering:**
   - In the raw dataset, `property_value`, `LTV`, and `dtir1` are missing ~41–45% of the time on defaults (`Status=1`) vs. ~0–7% on non-defaults (`Status=0`). Imputing them would leak the target through missingness patterns.
   - Dropping rows with missing `income`, `property_value`, `LTV`, `dtir1`, or `term` removes **~44.5% of the original defaulters** (36,639 → 20,316 default rows) while keeping ~92.9% of non-defaults (112,031 → 104,092 rows), reducing the overall positive rate from **24.64%** to **16.33%** across 124,408 clean rows.
   - **Validity constraint:** Because of this selection bias, the baseline model is only valid for loan applications that provide complete numeric records.
2. **Constant / near-constant columns dropped:**
   - `year` (single value `2019`), `construction_type` (99.98% `sb`, only 30 `mh` rows), `Secured_by` (99.98% `home`, only 30 `land` rows), and `Security_Type` (99.98% `direct`, only 30 `Indriect` rows) are excluded so they do not pollute drift reports as perpetual "no drift" features.
3. **Leakage columns dropped:**
   - `rate_of_interest`, `Interest_rate_spread`, and `Upfront_charges` are missing 99.5–100% of the time for defaults and are excluded as post-decision leakage.
   - `lump_sum_payment`: in clean data, `lpsm` (2,065 rows) defaults **66.25%** of the time vs. **15.49%** for `not_lpsm` (122,343 rows). Because it behaves as a post-origination payment/workout indicator rather than a clean application-time feature, it is excluded as leakage.
4. **Sensitive / protected columns (`Gender`, `age`):**
   - `Gender` and `age` are excluded from model training and serving inputs (`FEATURE_COLUMNS`) to avoid protected-attribute discrimination in underwriting predictions. They are preserved only as non-feature audit columns in the split files for Phase 7 fairness-slice regression checks.
   - Together with dropping `lump_sum_payment` (leakage) and the 3 near-constant columns (`construction_type`, `Secured_by`, `Security_Type`), this reduces the original 28 non-rate features to **22 active model features** (7 numeric, 15 categorical).
5. **Non-predictive drift demo feature (`Credit_Score`):**
   - `Credit_Score` has a near-random single-feature ROC-AUC of **0.5029** on this dataset. It is intentionally kept in `FEATURE_COLUMNS` so the drift simulator can demonstrate the key monitoring principle: **data drift in an unused/weak feature (`Credit_Score`) is a warning sign that does not degrade accuracy, whereas drift in high-impact features (`income`, `LTV`, `dtir1`) causes real performance drops**.

## Phase 3: Prediction Logging (PostgreSQL)

- **Schema ([`db/init.sql`](db/init.sql)):** Initializes `predictions` (primary key `request_id`, UTC `created_at TIMESTAMPTZ`, 22 separate typed feature columns preserving raw strings and `NULL`s, model output, `model_version`, and model-only `latency_ms`, indexed on `created_at` and `model_version`) and `labels` (for delayed true labels joined by `request_id`).
- **Connection pooling & modes ([`db/logger.py`](db/logger.py)):** Uses SQLAlchemy `QueuePool` (`ON CONFLICT (request_id) DO NOTHING`). Controlled via `PREDICTION_LOGGING_MODE` (`background` default via FastAPI `BackgroundTasks`, `sync`, or `off` for Phase 10 latency benchmarks).
- **Stream replay ([`simulator/replay.py`](simulator/replay.py)):** Replays rows from `data/splits/stream_pool.csv` to `POST /predict` with deterministic `request_id` values.
- **Environment setup:** Copy `.env.example` to `.env` before running `docker compose up -d --build`.

## Phase 4: Drift Monitoring (Evidently 0.7.23)

- **Scheduled monitor ([`monitor/drift_job.py`](monitor/drift_job.py), `monitor` Docker service):** Polls PostgreSQL for unprocessed rows since the latest `window_end` in `drift_runs` (default `DRIFT_WINDOW_SIZE=1000`, `DRIFT_MIN_ROWS=500`, `DRIFT_INTERVAL_SECONDS=30`) so restarts never reprocess old windows.
- **Reference data:**
  - **Input features (22 columns):** Compared against `data/splits/train.csv`.
  - **Prediction drift (`default_probability`):** Compared against validation-set predictions (`data/splits/val.csv`) cached per `model_version` — not training predictions, which would be overconfident and cause false alarms.
- **Drift methods (chosen over KS to avoid over-firing on large windows):**
  - Numeric features & `default_probability`: **Wasserstein distance** (`num_method="wasserstein"`, threshold `0.1`).
  - Categorical features: **Jensen-Shannon divergence** (`cat_method="jensenshannon"`, threshold `0.1`).
- **Storage & Reports:** Writes run summaries to `drift_runs`, long-format per-feature scores to `feature_drift_scores`, and interactive Evidently HTML reports to the shared `drift_reports` volume (`/reports`, retaining the newest `DRIFT_MAX_HTML_REPORTS=20` timestamped reports).
- **Replay support (`simulator/replay.py`):** Supports `--shuffle --seed <N>` to replay shuffled passes with fresh `request_id` values for multi-window Phase 5 threshold tuning.

## Phase 5: Threshold Tuning & Decision Rules

- **Pure decision rules ([`monitor/rules.py`](monitor/rules.py)):** Combines per-feature threshold (`0.10`), minimum feature count (`K=1`), importance-weighted cutoff (`min_weighted_drift=0.015` from `artifacts/feature_importances.json`), and consecutive persistence (`M=3` windows read from PostgreSQL `drift_runs` so container restarts preserve streak state).
- **Offline threshold study ([`monitor/threshold_study.py`](monitor/threshold_study.py), [`docs/threshold_study.md`](docs/threshold_study.md)):** Tuned across `480` stable windows (`20` shuffled passes) and `11` shift scenarios (numeric, categorical, multi-feature, sudden/gradual) using a `500`-row hop matching `DRIFT_MIN_ROWS`. A shift is classified as **actionable** if either its `AUC drop > 2σ_AUC` (`0.0392`) **or** its `F1 drop > 2σ_F1` (`0.0574` at the `0.5` threshold). Selected **`weighted_0.015_t0.10_M3`** (`0/480` false alarms, `1500 reqs` median delay on actionable shifts, `0/2` missed actionable shifts, and avoids `Credit_Score` noise).

## Phase 6: Alerting & Automated Challenger Retraining

- **Episode-based Telegram alerting ([`monitor/alerts.py`](monitor/alerts.py)):** Sends at most one alert per drift episode (`episode_id` increments when `rule_triggered` or `perf_degraded` turns `True` after a clear state and persists in `alerts`), scrubs `TELEGRAM_BOT_TOKEN` from all error strings/logs (`sanitize_token`), and posts to Telegram Bot API with a `5s` timeout. Missing credentials or network failures log locally and record `sent=false` with `send_error` in `alerts`.
- **Guarded challenger retraining ([`training/retrain.py`](training/retrain.py)):** Checks two guards before retraining: at least `RETRAIN_MIN_LABELLED=2000` recent labelled rows (expanded from `1,000` after the Phase 7 power study showed larger holdouts eliminate borderline CI misses) and at least `RETRAIN_COOLDOWN_REQUESTS=5000` predictions since the last registered challenger (`retrain_skipped` logged to `model_events` if blocked).
- **Group-aware `LoanID` holdout & weighted mix:** Splits the newest `30%` (`RETRAIN_HOLDOUT_FRAC=0.3`) of unique `LoanID` groups strictly by timestamp from up to `RETRAIN_RECENT_ROWS=5000` labelled rows so repeated replays never leak across train and holdout, saves `holdout_request_ids.json` plus model-specific `feature_reference.csv`, `prediction_reference.csv`, and `feature_importances.json` to MLflow, mixes older `70%` recent rows (`RETRAIN_RECENT_WEIGHT=3.0`) with `RETRAIN_OLD_SAMPLE=20000` baseline rows from `train.csv`, and sets `@challenger` without touching `@champion`.
- **Delayed label feeder & rolling performance (`simulator/release_labels.py`, `drift_runs`):** Releases ground-truth labels into `labels` after a configurable request lag (`--delay 500`), tracks `rolling_labelled_count`, `rolling_auc`, and `rolling_f1` from `500+` labels, and triggers `perf_degraded` once `2,000` labels exist against the active champion's baseline (`0.8015` AUC / `0.4857` F1 for baseline `v3`, or the promoted version's holdout AUC / F1 minus `2σ`).

## Phase 7: Champion-vs-Challenger Promotion Gate & Rollback

- **Paired-bootstrap promotion gate ([`training/promote.py`](training/promote.py)):** Downloads the challenger run's `holdout_request_ids.json`, joins `predictions` and `labels`, requires at least `PROMOTE_MIN_HOLDOUT_ROWS=500` rows and `PROMOTE_MIN_HOLDOUT_POSITIVES=80` positives (otherwise `deferred_insufficient_holdout`), loads both versions fresh from MLflow, interleaves inference timing across 15 repeats, and promotes **only if all four checks pass** (supports `--dry-run`):
  1. `F1@0.5` gain $\ge$ `PROMOTE_MIN_F1_MARGIN` (`0.02`),
  2. `5,000`-resample paired-bootstrap (fixed `seed=42`) 95% lower CI bound for $\Delta F1$ strictly $> 0$,
  3. `ROC-AUC` regression no worse than `-PROMOTE_MAX_AUC_DROP` (`-0.01`), and
  4. slowdown does not exceed **both** `+25%` (`PROMOTE_MAX_LATENCY_INCREASE=0.25`) **and** `+5.0 ms` (`PROMOTE_MIN_LATENCY_DIFF_MS=5.0`).
  - **Margin, sample-size & tolerance rationale:** In Phase 5, single-window F1 standard deviation across 1,000-row windows was `0.0287` and Phase 6's `income x2.5` retrain produced `+0.032` F1 within sampling noise on 900 rows. Requiring both a `+0.02` practical F1 floor and a positive 95% paired-bootstrap lower bound filters out harmless-shift challengers while approving real recovery. Raising `RETRAIN_MIN_LABELLED` to `2,000` and `RETRAIN_RECENT_ROWS` to `5,000` with `5,000` deterministic resamples (`seed=42`) ensures borderline `750`-row episodes can escalate via open-episode retry to `1,350+` holdout rows where power reaches `100%`. Requiring both `> +25%` and `> +5 ms` prevents sub-5ms container CPU jitter from blocking promotion across identical-depth XGBoost trees.
- **Safe promotion, rejection & open-episode retry:** Promotion tags `previous_champion_version`, moves `@champion`, calls `POST /reload`, and verifies `GET /health` reports the new version—automatically reverting `@champion` and logging `rolled_back` if verification fails. Rejection logs `rejected`, tags the version, clears `@challenger`, and retries open episodes after `5,000` requests up to `MAX_EPISODE_RETRAIN_ATTEMPTS=2` before escalating a `needs_human_review` alert.
- **One-command & automatic rollback ([`training/rollback.py`](training/rollback.py), [`monitor/drift_job.py`](monitor/drift_job.py)):** `python -m training.rollback` restores `previous_champion_version`, reloads the API, verifies `/health`, and logs `rolled_back` without restarting `monitor`. Because each MLflow version carries its own `reference_data/` and `feature_importances/`, promotion and rollback switch the monitor's baseline automatically and reset the consecutive drift streak and open episode. An automatic guard rolls back if post-promotion rolling F1 (`2,000` labelled predictions) drops below `holdout_f1 - 2σ_F1`.

### Phase 7 Null Study, Power Study & Live Benchmark Results

- **False promotion vs. harmful-drift promotion rate ([`training/null_study.py`](training/null_study.py)):**
  - **False promotion rate on stable data:** **`2.0%` (`2/100`)** across `100` stable retrain + `--dry-run` cycles (`RETRAIN_RECENT_ROWS=5000`, `1,500` holdout rows/cycle; mean `ΔF1 = -0.000561`, range `-0.0449` to `+0.0314`).
  - **Promotion rate on harmful drift (`multi`: `income x1.8, loan_amount x1.6, LTV x1.4`):** **`80.0%` (`24/30`)** at `2,500` recent rows (`750` holdout rows, `mean ΔF1 = +0.0896`) rising to **`100.0%` (`30/30`)** at `4,500` recent rows (`1,350` holdout rows, `mean ΔF1 = +0.1269`, `min ΔF1 = +0.0992`).
- **Live Scenario A on final build (`income x2.5`, harmless drift):**
  - *Trigger & timing:* `rolling_perf` stayed healthy (`rolling_auc=0.7838`, `rolling_f1=0.4676`), so **`weighted_0.015_t0.10_M3`** fired at **Run #4** (`3` consecutive windows).
  - *Outcome:* Challenger `v11` evaluated on `1,050` holdout rows (`179` positives): `F1 = 0.5000` vs champion `v3` `0.4729` (`ΔF1 = +0.0271`, `95% CI [-0.0221, +0.0752]`, `ΔAUC = -0.0061`) -> **`rejected`**, `@challenger` cleared, `@champion` & `/health` remained `v3`.
- **Live Scenario B on final build (`multi`: `income x1.8, loan_amount x1.6, LTV x1.4`, harmful drift):**
  - *Before drift (`v3`, Run #1, `500` labels):* `rolling_auc = 0.7775`, `rolling_f1 = 0.4316`.
  - *During drift (`v3`, Run #2 -> Run #3, `1,500 -> 2,000` labels):* **`rolling_performance_guard`** fired at **Run #3** (`rolling_auc = 0.6204`, `rolling_f1 = 0.2999`, `perf_degraded = True`), before `M=3` feature persistence (`consecutive_count = 2`). Delivered live Telegram alert (`alerts.sent = true`, `send_error` empty). Challenger `v12` evaluated on `750` holdout rows (`115` positives): `F1 = 0.3620` vs champion `v3` `0.2934` (`ΔF1 = +0.0685`, `95% CI [+0.0143, +0.1232]`, `ΔAUC = +0.0377`, latency `-24.25%`) -> **`promoted`** (`v3 -> v12`, `/health` confirmed `v12`).
  - *After promotion (`v12`):* On fresh `multi` traffic (`Runs #4–5`), `v12` recorded `0` drifted features on Run #4 (`consecutive_count = 0`) and recovered to `rolling_auc = 0.7219`, `rolling_f1 = 0.4204` (Run #5, `1,500` labels) -> `0.7357` AUC / `0.4349` F1 (Run #6, `2,000` labels). Evaluated directly on `2,000` fresh out-of-sample rows each: on **`fresh_multi_2000`**, `v12` scored **`F1 = 0.3796, AUC = 0.6997`** vs `v3` `F1 = 0.3055, AUC = 0.6351`; on **`fresh_stable_2000`**, `v12` retained **`F1 = 0.4694, AUC = 0.7953`** vs `v3` `F1 = 0.5152, AUC = 0.8276`.
- **Hot Rollback (`python -m training.rollback` without restarting `monitor`):** Restored `@champion` and `/health` back to `v3`, logged `rolled_back` in `model_events`, and switched the un-restarted `monitor` container back to `v3`'s reference on its next tick (`0` drifted features on stable traffic).

## Phase 8: Live Monitoring Dashboard (Streamlit)

- **Read-only dashboard ([`dashboard/app.py`](dashboard/app.py), `dashboard` service on `:8501`):** Auto-refreshes live sections via `@st.fragment(run_every="10s")` and caches SQL aggregations via `@st.cache_data(ttl=10)`. All SQL lives in [`dashboard/queries.py`](dashboard/queries.py), all Plotly figures with IST (`Asia/Kolkata`) axes and `add_vline` lifecycle event markers live in [`dashboard/charts.py`](dashboard/charts.py), and MLflow alias / `/health` status lives in [`dashboard/mlflow_info.py`](dashboard/mlflow_info.py).
- **Sections:** Status bar (`@champion`, `@challenger`, `/health`, open episode, last lifecycle transition), requests/min & total traffic, per-minute `p50`/`p95` latency split by `model_version`, drift score + threshold over runs, latest per-feature drift bar chart, rolling AUC & F1 with shaded baseline `± 2σ` bands, label-free predicted default rate per 500-request block (bounded to the latest `50,000` rows), events timeline table, and embedded Evidently HTML report dropdown (`drift_reports:/reports:ro`).
- **Read-only database role (`dashboard_ro`):** Automatically provisioned for fresh volumes in [`db/init.sql`](db/init.sql). On an **existing** PostgreSQL volume (since `init.sql` only executes on initial volume creation), run the one-time grant via `psql` without `docker compose down -v`:
  ```sql
  CREATE ROLE dashboard_ro WITH LOGIN PASSWORD 'dashboard_ro_local_secret';
  GRANT CONNECT ON DATABASE drift_watchdog TO dashboard_ro;
  GRANT USAGE ON SCHEMA public TO dashboard_ro;
  GRANT SELECT ON ALL TABLES IN SCHEMA public TO dashboard_ro;
  ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO dashboard_ro;
  ```
- **Tests ([`tests/test_phase8_dashboard.py`](tests/test_phase8_dashboard.py)):** Covers zero-SQL separation in `app.py`, empty/populated query & chart builds, `streamlit.testing.v1.AppTest` empty and populated smoke tests, a `50,000`-row query responsiveness benchmark (`< 2.0s`), and live `dashboard_ro` `INSERT` permission denial + HTTP `200` verification on `:8501`.

## Phase 9: Interactive Drift Simulation & Reset

- **FastAPI simulator service ([`simulator/service.py`](simulator/service.py), [`simulator/transforms.py`](simulator/transforms.py), `simulator` service on `:8001`):** Exposes `POST /simulate`, `GET /simulate/status`, and `POST /reset` driven asynchronously from [`dashboard/simulator_client.py`](dashboard/simulator_client.py) with live progress checklists and automatic button disabling while a run is active.
- **Three scenarios (sudden & gradual linear ramp):**
  - **`harmful` (`income x1.8, loan_amount x1.6, LTV x1.4`, `5,000` rows):** Triggers alert + staged retrain (`2,000` labels first, automatic retry at `4,500` labels if rejected) -> **`promoted`** (`5/5` consecutive seeded runs promoted on attempt 1 in `20.7s–42.2s` end-to-end on local Docker via `POST /predict_batch`, in-memory reference caching, and `4,500` delayed labels).
  - **`harmless` (`income x2.5`, `3,000` rows):** Fires data drift rule and trains a challenger -> **`rejected`** cleanly by the gate.
  - **`concept` (`LTV > 75` probabilistic label flip, `3,000` rows):** Input features remain unchanged (`0` drift-rule triggers across all windows) while **`rolling_performance_guard`** fires at `2,000` labels with `weighted_drift = 0.0` and `drifted_features_count = 0`.
- **Public demo safety (`DEMO_MODE`):**
  - `POST /simulate` and `POST /reset` return HTTP `403` when `DEMO_MODE=false`.
  - Concurrent `POST /simulate` requests return HTTP `409`, cooldowns prevent spam between runs, a PostgreSQL advisory lock (`90210`) prevents `monitor` background ticks from colliding with active simulations, and Telegram outbound alerts are disabled (`telegram_disabled_demo_mode`) when `DEMO_MODE=true`.
  - `POST /reset` cancels any active simulation, truncates operational Postgres tables (`predictions`, `labels`, `drift_runs`, `feature_drift_scores`, `alerts`, `model_events`), moves `@champion` back to `BASELINE_MODEL_VERSION` (`v3`), clears `@challenger` (never deleting MLflow model versions), and verifies `POST /reload` + `/health`.
- **Tests ([`tests/test_phase9_simulator.py`](tests/test_phase9_simulator.py)):** Covers exact multiplier & null preservation, `LTV > 75` segment isolation for concept drift, monotonic gradual ramp, `DEMO_MODE=false` `403` gating, `409` concurrency lock, repeated 3-cycle `POST /reset`, dashboard demo controls `AppTest`, and live end-to-end verification across all three scenarios + mid-run resets.

## Phase 10: Load Testing, Idempotent Bootstrap & CI/CD

- **Locust load benchmarks ([`benchmarks/locustfile.py`](benchmarks/locustfile.py), [`benchmarks/run_load_test.py`](benchmarks/run_load_test.py), [`docs/load_test.md`](docs/load_test.md)):** Benchmarks `POST /predict` across all three `PREDICTION_LOGGING_MODE` configurations (`10` concurrent `HttpUser`s, `5 users/s` spawn rate, `30s` per mode after a `20`-request warmup on a single Uvicorn worker):
  - `sync` (inline DB write): `3,050` requests, `0.00%` failures, `105.93` RPS, `89 ms` p50 / `140 ms` p95 / `200 ms` p99.
  - `background` (`BackgroundTasks`): `2,928` requests, `0.00%` failures, `101.68` RPS, `93 ms` p50 / `140 ms` p95 / `190 ms` p99.
  - `off` (inference only): `3,468` requests, `0.00%` failures, `119.79` RPS, `79 ms` p50 / `120 ms` p95 / `160 ms` p99.
- **Idempotent MLflow bootstrap ([`training/bootstrap.py`](training/bootstrap.py), `bootstrap` service in [`docker-compose.yml`](docker-compose.yml)):** Runs as a one-shot init container before `api`, `monitor`, `dashboard`, and `simulator`. Resolves the baseline model by `baseline=true` tag (`find_baseline_version` / `resolve_baseline_version`), tags an existing `@champion` if present without retraining, restores `@champion` if missing, or runs `split_dataset` + `train_and_log_baselines` on a fresh registry.
- **CI workflow ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Triggered on pushes and pull requests to `master` and `main` with two jobs:
  - `lint-and-test`: Python `3.13`, `ruff check .`, and `pytest -m "not integration" -v`.
  - `docker-build`: Matrix Docker Buildx verification for `Dockerfile` (`api`), `Dockerfile.monitor` (`monitor`), and `Dockerfile.dashboard` (`dashboard`).

## Write Reliability & Observability

Prediction logging to PostgreSQL (`predictions` table via SQLAlchemy `QueuePool`) is non-fatal: a failed write is recorded in memory but never fails or blocks `/predict`. Logging runs in one of three modes (`background`, `sync`, `off`) controlled by `PREDICTION_LOGGING_MODE`.

`GET /health` exposes live logging counters under `logging_stats`:

```json
{"mode": "background", "enabled": true, "total_attempts": 0, "succeeded": 0, "failed": 0, "last_error": null}
```

`failed` and `last_error` show whether predictions are being lost to the database. The counters are in-memory (per worker process) and reset when the API restarts.

### Load-test validation (Locust, 10 users, 30 s per mode)

| Logging mode | Requests | HTTP failures | RPS | p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `sync` (inline DB write) | 3,050 | 0 (0.00%) | 105.93 | 140 |
| `background` (`BackgroundTasks`) | 2,928 | 0 (0.00%) | 101.68 | 140 |
| `off` (inference only) | 3,468 | 0 (0.00%) | 119.79 | 120 |
| **Total** | **9,446** | **0 (0.00%)** | — | — |

Full methodology and raw CSV artifacts are in [`docs/load_test.md`](docs/load_test.md).

## Limitations

- **`POST /reload` uses a shared service token (`ADMIN_TOKEN`):** `POST /reload` requires the `X-Admin-Token` header matching `ADMIN_TOKEN` (constant-time `hmac.compare_digest`, returning `401` if unset or invalid). For multi-user production environments, replace or augment this shared token with per-user RBAC / OAuth2-JWT.
- **Prediction logging failures are non-fatal:** If PostgreSQL is unavailable, [`PostgresPredictionLogger`](db/logger.py) catches the error, increments the `failed` counter exposed on `/health`, and continues serving `/predict` so database outages never take down inference.
- **Complete-case validity:** As noted in the selection-bias section above, the model is trained and calibrated only on complete-numeric loan applications (`16.33%` base default rate vs. `24.64%` raw).

