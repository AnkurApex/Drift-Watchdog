# Drift Watchdog

[![CI](https://github.com/AnkurApex/Drift-Watchdog/actions/workflows/ci.yml/badge.svg)](https://github.com/AnkurApex/Drift-Watchdog/actions/workflows/ci.yml)

A loan default model that watches itself. Drift Watchdog serves predictions, checks incoming data for drift, alerts once per incident, retrains a challenger model, and swaps it in only if it is provably better. If it isn't, the challenger is rejected. If a promoted model misbehaves, it rolls back.

**Dataset:** `Loan_Default.csv` (`148,670` rows, target `Status`). **Stack:** FastAPI, XGBoost, MLflow, PostgreSQL, Evidently, Streamlit, Docker Compose.

<!-- TODO: add docs/dashboard.png (or a short GIF of a harmful-drift run) here -->

## Why

A model that was good at launch gets worse when real-world data shifts, and nobody notices until the damage is done. Retraining blindly is risky too, because a new model can be worse than the old one. This project handles both problems: detect real drift without crying wolf, and promote a new model only with statistical evidence.

## Results

| Area | Result |
| :--- | :--- |
| **Baseline model (`v3`, XGBoost)** | `0.8012` ROC-AUC, `0.4859` F1 on held-out data (`0.8116` validation AUC) |
| **Serving speed** | `101.7 req/s` at `140 ms` p95 with async logging; `119.8 req/s` at `120 ms` p95 without logging; `0%` errors |
| **Drift detection** | `0` false alarms in `480` stable windows; `0` of `2` actionable shifts missed; median delay `1,500` requests |
| **Promotion gate** | `2` false promotions in `100` stable runs (`2%`); `30` of `30` promotions on harmful drift |
| **Live recovery** | Rolling ROC-AUC fell to `0.6204` under drift, then recovered to `0.7357` after the promoted challenger took over |
| **Simulator** | `5` of `5` harmful-drift runs promoted in `20.7` to `42.2` seconds end to end |
| **Tests** | `54` passing (`47` unit, `7` live Docker integration) |

## How it works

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

- **Serve.** The API loads the model tagged `@champion` from MLflow and logs every prediction to PostgreSQL. Logging never blocks or fails a request.
- **Monitor.** Every 30 seconds the monitor takes a window of recent requests (`1,000` rows) and compares it with the training data using Evidently: Wasserstein distance for numeric columns, Jensen-Shannon for categorical ones.
- **Decide.** A drift alarm needs a drifted feature above `0.10`, an importance-weighted score above `0.015`, and three windows in a row. A second guard watches rolling AUC and F1 once labels arrive, and can fire earlier. These thresholds came from an offline study ([`docs/threshold_study.md`](docs/threshold_study.md)).
- **Alert.** One Telegram message per drift episode, not one per window.
- **Retrain.** A challenger trains on recent labelled data. The holdout split is grouped by `LoanID`, so the same loan never lands in both train and test.
- **Promote or reject.** The challenger must pass all four checks below. Otherwise it is rejected and `@champion` stays put.
- **Roll back.** `python -m training.rollback` restores the previous champion. An automatic rollback also triggers if F1 drops after a promotion.

## The promotion gate

A challenger becomes champion only if all of these hold on a fresh holdout:

1. F1 improves by at least `0.02`.
2. The `95%` lower bound of a paired bootstrap (`5,000` resamples, fixed seed) on the F1 gain is above zero.
3. ROC-AUC does not drop by more than `0.01`.
4. Inference is not slower by both `25%` and `5 ms`.

In the simulator, `income x2.5` (harmless drift) produced a challenger that was rejected, while `income x1.8, loan_amount x1.6, LTV x1.4` (harmful drift) produced one that was promoted.

## Services

| Service | Port | What it does |
| :--- | :--- | :--- |
| `postgres` | `5432` | Predictions, labels, drift runs, alerts, model events |
| `mlflow` | `5000` | Model registry with `@champion` and `@challenger` aliases |
| `bootstrap` | none | One-shot setup: splits data, trains a baseline, tags `@champion`. Safe to rerun |
| `api` | `8000` | `/predict`, `/predict_batch`, `/health`, and `/reload` (needs `X-Admin-Token`) |
| `monitor` | none | Drift checks, alerts, retraining, promotion, rollback |
| `dashboard` | `8501` | Read-only Streamlit UI with drift charts, rolling metrics and Evidently reports |
| `simulator` | `8001` | Injects `harmful`, `harmless` or `concept` drift for demos |

## Quickstart

1. Download `Loan_Default.csv` from Kaggle (Loan Default dataset) and put it in the repo root. It is not tracked in git.
2. Create your env file: `cp .env.example .env` (PowerShell: `Copy-Item .env.example .env`).
3. Start everything: `docker compose up -d --build`. The first run trains the baseline model.
4. Open the dashboard at `http://localhost:8501`, API docs at `http://localhost:8000/docs`, and MLflow at `http://localhost:5000`.
5. To watch the system react, use the simulator controls in the dashboard. There are three scenarios:
   - **`harmful`:** key features shift and accuracy drops. Expect an alert, a retrain and a promotion.
   - **`harmless`:** a shift that does not hurt accuracy. Expect a challenger that gets rejected.
   - **`concept`:** inputs look normal but the link to the label changes. Only the rolling-performance guard catches this.
   Set `DEMO_MODE=true` to enable the simulator endpoints. With it off they return `403`.
6. Run the checks:
   ```bash
   ruff check .
   pytest -m "not integration" -v        # 47 unit tests, also run in CI
   RUN_INTEGRATION=1 pytest -v           # all 54, needs the stack running
   ```

## Load test

Locust, `10` users, `30` seconds per mode, one Uvicorn worker. Logging mode is set with `PREDICTION_LOGGING_MODE`.

| Logging mode | Requests | Failures | Req/s | p95 |
| :--- | ---: | ---: | ---: | ---: |
| `sync` (inline DB write) | 3,050 | 0 | 105.93 | 140 ms |
| `background` (default) | 2,928 | 0 | 101.68 | 140 ms |
| `off` (inference only) | 3,468 | 0 | 119.79 | 120 ms |

Logging costs about `20 ms` at p95. `/health` shows live counters (`total_attempts`, `succeeded`, `failed`, `last_error`) so lost log writes are visible. Details in [`docs/load_test.md`](docs/load_test.md).

## Data decisions

- **22 features (`7` numeric, `15` categorical).** I dropped columns that leak the target (`rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `lump_sum_payment`), columns that never change, and the protected attributes `Gender` and `age`. The protected columns stay in the split files only for fairness audits.
- **No imputation.** `property_value`, `LTV` and `dtir1` are missing far more often for defaults (about `41` to `45%`) than for non-defaults (`0` to `7%`), so filling them in would leak the label through missingness. I kept complete rows only.
- **`Credit_Score` stays on purpose.** On its own it scores `0.5029` AUC, close to random. Drift in it is a warning that should not trigger a retrain, which is a handy test of the harmless-vs-harmful logic.
- **One decision threshold (`0.5`)** in training, evaluation and serving, so champion and challenger F1 scores are comparable.

## Limitations

- Complete-case filtering removes about `44.5%` of defaulters, so the default rate in the clean data is `16.33%` against `24.64%` raw. The model is only valid for applications with complete numeric records.
- Drift is simulated by transforming real rows. It has not been tested against real production traffic.
- `/reload` uses one shared `ADMIN_TOKEN`. A multi-user deployment would need per-user auth.
- If PostgreSQL goes down, predictions keep being served but are not logged, so monitoring has gaps until it returns.
- CI runs lint, the `47` unit tests and Docker builds. The `7` integration tests need the full stack and run locally.

## More detail

- [`docs/DETAILS.md`](docs/DETAILS.md): the phase-by-phase build notes, with every parameter and study result
- [`docs/threshold_study.md`](docs/threshold_study.md): how the drift thresholds were chosen
- [`docs/load_test.md`](docs/load_test.md): load test method and raw numbers
- [`DECISIONS.md`](DECISIONS.md): design decisions and the reasons behind them
