# AGENTS.md — Engineering Standards, Rules & Multi-Agent Collaboration

This file defines the coding standards, engineering rules, quality benchmarks, and multi-agent collaboration workflow for **Drift Watchdog** (`d:\project 1`).

---

## 1. Coding Standards & Engineering Rules

- **Language & Runtime:** Python `3.13` (configured in `pyproject.toml`).
- **Formatting & Linting (`ruff`):**
  - Line length: `120`.
  - Enabled lint rules: `E`, `F`, `W`, `B` (ignoring `E402`, `E501`, `B017`, `B905`).
  - All changes must pass `ruff check .` with zero errors before merge.
- **Modularity & Separation of Concerns:**
  - `app/` — FastAPI inference service, Pydantic schemas, MLflow model loader (`@champion`). Keep inference latency independent of DB failures (non-fatal logging).
  - `monitor/` — Evidently `0.7.23` drift jobs, pure decision rules (`monitor/rules.py`), episode-based alerting (`monitor/alerts.py`).
  - `training/` — Data splitting, training, guarded challenger retraining, paired-bootstrap promotion gate, and rollback.
  - `dashboard/` — Read-only Streamlit UI (`dashboard_ro` role). **Zero SQL** in `dashboard/app.py`; keep all SQL in `dashboard/queries.py` and all Plotly figures in `dashboard/charts.py`.
  - `simulator/` — Drift injection transforms and stream replay (`DEMO_MODE` gated).
  - `db/` — PostgreSQL schema (`db/init.sql`) and pooled logger (`db/logger.py`).
- **Data & ML Integrity:**
  - Never impute `property_value`, `LTV`, or `dtir1` (missingness leaks target `Status`).
  - Never include protected attributes (`Gender`, `age`) or leakage columns (`rate_of_interest`, `Interest_rate_spread`, `Upfront_charges`, `lump_sum_payment`) in `FEATURE_COLUMNS`.
  - Keep `PREDICTION_THRESHOLD = 0.5` (`training/config.py`) consistent across training, validation, and serving.
  - Never leak `LoanID` across train and holdout splits during retraining.

---

## 2. Quality Benchmarks (`standards.config`)

1. **SOLID Principles:** Keep pure business rules (e.g., `monitor/rules.py`, `simulator/transforms.py`) decoupled from I/O, DB, and HTTP layers.
2. **OWASP Security:**
   - Never log or expose secrets (`TELEGRAM_BOT_TOKEN` must pass through `sanitize_token`; `.env` is gitignored).
   - Use parameterized SQLAlchemy queries; enforce `dashboard_ro` least-privilege read-only access for the dashboard.
   - Gate destructive/demo endpoints (`POST /simulate`, `POST /reset`) behind `DEMO_MODE=true`.
   - `POST /reload` requires `X-Admin-Token` matching `ADMIN_TOKEN` (`hmac.compare_digest`, returning `401` when unset or invalid); upgrade to per-user RBAC/JWT for multi-tenant production.
3. **Accessibility (A11Y) & UX:**
   - Dashboard charts (`dashboard/charts.py`) must use clear axis labels, `Asia/Kolkata` (IST) timestamps, color-safe contrast, and descriptive titles.
   - Disable simulation buttons while a run is active to prevent accidental double-triggers.
4. **Production Readiness:**
   - Non-fatal DB logging in inference (`app/`), PostgreSQL advisory locks (`90210`) to prevent monitor/simulator collisions, healthchecks in `docker-compose.yml`, and automatic rollback if `/health` verification fails after promotion.

---

## 3. Multi-Agent Collaboration Pipeline (5 Roles)

When delegating or running multi-agent workflows on this repository, use the following 5 specialized roles in sequence:

| Step | Role | Ownership | Handoff / Done Criteria |
| :--- | :--- | :--- | :--- |
| **01** | **Design** | Problem framing, UX/API contract, data-audit & fairness constraints | Approved schema/API/UI spec; no protected or leakage features added. |
| **02** | **Arch** | System boundaries, DB schema (`db/init.sql`), MLflow alias flow, ADR logging | Architecture changes documented in `DECISIONS.md` and `MEMORY.md`. |
| **03** | **Dev** | Implementation across `app/`, `monitor/`, `training/`, `dashboard/`, `simulator/` | Clean, modular code passing `ruff check .` with no duplicated logic. |
| **04** | **QA** | Unit & integration tests (`tests/`), bootstrap/drift-rule verification, A11Y/security checks | `pytest -m "not integration" -v` passes; edge cases & regressions covered. |
| **05** | **Deploy** | Dockerfiles, `docker-compose.yml`, `.github/workflows/ci.yml`, rollback verification | Containers build cleanly; `/health` & `:8501` verified; rollback tested. |
