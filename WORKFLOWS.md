# WORKFLOWS.md — Development, Testing, Debugging & Deployment

Standard operating workflows for **Drift Watchdog**.

---

## 1. Development Setup

1. **Environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in PostgreSQL credentials (`POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`), `DEMO_MODE`, and optional Telegram settings.
2. **Python dependencies (local dev / testing):**
   ```powershell
   pip install -r requirements.txt ruff
   ```

---

## 2. Quality Gates (`ci-checks`)

Run these locally before every commit or PR (matches `.github/workflows/ci.yml`):

```powershell
# 1. Lint check
ruff check .

# 2. Fast unit tests (excludes live Docker/MLflow integration tests)
pytest -m "not integration" -v
```

To run full integration tests (requires running Docker Compose stack):
```powershell
pytest -v
```

---

## 3. Stack Deployment & Operations (Docker Compose)

```powershell
# Build and start all services (postgres, mlflow, bootstrap, api, monitor, dashboard, simulator)
docker compose up -d --build

# Check service health
docker compose ps
curl http://localhost:8000/health
```

- **API:** `http://localhost:8000` (`/predict`, `/predict_batch`, `/reload`, `/health`)
- **MLflow UI:** `http://localhost:5000`
- **Streamlit Dashboard:** `http://localhost:8501`
- **Simulator:** `http://localhost:8001` (`/simulate`, `/simulate/status`, `/reset`)

---

## 4. Stream Replay, Labels & Retraining

```powershell
# Replay stream traffic with fresh request IDs
python -m simulator.replay --shuffle --seed 42

# Release delayed ground-truth labels
python -m simulator.release_labels --delay 500

# Dry-run champion vs challenger promotion check
python -m training.promote --dry-run
```

---

## 5. Debugging & Rollback

- **View service logs:**
  ```powershell
  docker compose logs -f api monitor
  ```
- **Hot rollback to previous champion (no `monitor` restart required):**
  ```powershell
  python -m training.rollback
  ```
- **Demo reset (when `DEMO_MODE=true`):**
  Call `POST http://localhost:8001/reset` (truncates operational Postgres tables, restores `@champion` to `v3`, clears `@challenger`, and reloads API).
- **Existing Postgres volume missing `dashboard_ro`:**
  Run the `CREATE ROLE dashboard_ro ...` grant snippet documented in `README.md` (Phase 8 section) instead of wiping volumes.
