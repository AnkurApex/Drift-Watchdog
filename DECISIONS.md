# DECISIONS.md — Architecture Decisions & Iteration Log

This file records key technical decisions, trade-offs, and iteration outcomes for **Drift Watchdog**.

---

## ADR-001: Complete-Case Filtering Over Imputation
- **Context:** `property_value`, `LTV`, and `dtir1` are missing ~41–45% of the time on defaults (`Status=1`) vs. ~0–7% on non-defaults (`Status=0`).
- **Decision:** Drop incomplete numeric rows rather than imputing them; drop leakage (`rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `lump_sum_payment`), near-constant (`year`, `construction_type`, `Secured_by`, `Security_Type`), and protected (`Gender`, `age`) columns.
- **Consequence:** Avoids target leakage via missingness patterns and reduces active schema to 22 features, with the documented constraint that the model is valid only for complete-numeric applications.

## ADR-002: Validation-Set Predictions as Prediction Drift Reference
- **Context:** Comparing live `default_probability` against training-set predictions caused false alarms due to training overconfidence.
- **Decision:** Cache validation-set (`data/splits/val.csv`) predictions per `model_version` in MLflow artifacts and use them as the prediction-drift reference.
- **Consequence:** Eliminates false prediction-drift alerts while keeping references version-coupled to `@champion`.

## ADR-003: Wasserstein & Jensen-Shannon Over KS Test
- **Context:** Kolmogorov-Smirnov (KS) over-fires on large windows (`DRIFT_WINDOW_SIZE=1000`).
- **Decision:** Use Wasserstein distance (`0.1`) for numeric features and `default_probability`, and Jensen-Shannon divergence (`0.1`) for categorical features in Evidently `0.7.23`.
- **Consequence:** Stable false-alarm control across large request windows.

## ADR-004: Importance-Weighted Persistence Rule (`weighted_0.015_t0.10_M3`)
- **Context:** Weak features like `Credit_Score` (`AUC = 0.5029`) can drift without harming model accuracy.
- **Decision:** Require `min_weighted_drift = 0.015` (using `artifacts/feature_importances.json`) across `M = 3` consecutive windows (`drift_runs` persisted in PostgreSQL).
- **Consequence:** Achieved `0/480` false alarms and `0/2` missed actionable shifts in the Phase 5 threshold study (`docs/threshold_study.md`).

## ADR-005: Group-Aware `LoanID` Holdout & Paired-Bootstrap Promotion Gate
- **Context:** Repeated stream replays can duplicate `LoanID` rows; single-window F1 noise (`σ = 0.0287`) can cause false promotions on harmless shifts.
- **Decision:** Split the newest `30%` of unique `LoanID` groups strictly by timestamp; require `>= 2,000` labelled rows before retraining; promote only if `ΔF1 >= 0.02`, 5,000-resample paired-bootstrap 95% lower CI `> 0`, `ΔAUC >= -0.01`, and latency within `max(+25%, +5.0 ms)`.
- **Consequence:** `2.0%` (`2/100`) false promotion rate on stable data and `100.0%` (`30/30`) promotion rate on harmful drift at `4,500` recent rows.

## ADR-006: Read-Only Dashboard Role (`dashboard_ro`) & SQL Separation
- **Context:** Streamlit dashboard (`:8501`) should never mutate operational tables.
- **Decision:** Provision `dashboard_ro` (`SELECT`-only) in `db/init.sql` and enforce zero SQL in `dashboard/app.py` (all SQL in `dashboard/queries.py`).
- **Consequence:** Verified via `tests/test_phase8_dashboard.py` (`INSERT` denied, `< 2.0s` query latency at `50,000` rows).

## ADR-007: `DEMO_MODE` Gating & Advisory Lock (`90210`) for Simulator
- **Context:** Public/demo deployments must prevent concurrent simulation runs and monitor collisions.
- **Decision:** Gate `POST /simulate` and `POST /reset` behind `DEMO_MODE=true`, return `409` on concurrent runs, disable outbound Telegram alerts in demo mode, and use PostgreSQL advisory lock `90210`.
- **Consequence:** Deterministic, collision-free end-to-end drift demos and clean one-click resets to baseline `v3`.
