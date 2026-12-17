# Stack & Tooling Inventory (Verified)

Verified against `requirements.txt`, `pyproject.toml`, `.github/workflows/ci.yml`, and `docker-compose.yml`.

## Core Python Stack (`Python 3.13`)

| Component | Package | Pinned Version | Notes |
| :--- | :--- | :--- | :--- |
| Numerics & Data | `numpy`, `pandas`, `scipy` | `2.5.4`, `2.3.2`, `1.16.3` | Data processing & statistical tests |
| ML & Boosting | `scikit-learn`, `xgboost` | `1.8.0`, `3.4.1` | Baseline & challenger pipelines |
| Model Registry | `mlflow` | `3.18.0` | Uses `@champion` / `@challenger` aliases |
| Drift & Charts | `evidently`, `plotly` | `0.7.23`, `5.24.1` | Evidently 0.7.x Report API (Wasserstein / JS) |
| API & Serving | `fastapi`, `uvicorn` | `0.141.1`, `0.34.0` | Inference & simulator services |
| Database | `SQLAlchemy`, `psycopg2-binary` | `2.0.36`, `2.9.12` | PostgreSQL 16-alpine (`QueuePool`) |
| Dashboard | `streamlit` | `1.58.0` | Read-only UI (`@st.fragment`, `@st.cache_data`) |
| Testing & Lint | `pytest`, `ruff` | `9.1.1`, CI latest | `pyproject.toml` (`line-length = 120`) |

## CI/CD Gates (`.github/workflows/ci.yml`)

- **Lint:** `ruff check .`
- **Unit Tests:** `pytest -m "not integration" -v`
- **Docker Builds:** `Dockerfile` (`api`), `Dockerfile.monitor` (`monitor`), `Dockerfile.dashboard` (`dashboard`)
