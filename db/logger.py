"""PostgreSQL prediction logging with connection pooling and failure isolation."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Optional, Protocol

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from training.config import FEATURE_COLUMNS

logger = logging.getLogger("drift_watchdog.db")

# Explicit mapping from API/model feature names to lowercase PostgreSQL column names.
FEATURE_TO_DB_COLUMN: dict[str, str] = {
    col: col.lower().replace("-", "_") for col in FEATURE_COLUMNS
}
DB_COLUMN_TO_FEATURE: dict[str, str] = {v: k for k, v in FEATURE_TO_DB_COLUMN.items()}

VALID_LOGGING_MODES = ("background", "sync", "off")


def get_logging_mode() -> str:
    """Read PREDICTION_LOGGING_MODE from environment ('background', 'sync', or 'off')."""
    mode = os.getenv("PREDICTION_LOGGING_MODE", "background").strip().lower()
    if mode not in VALID_LOGGING_MODES:
        logger.warning("Unknown PREDICTION_LOGGING_MODE=%r; defaulting to 'background'", mode)
        return "background"
    return mode


def build_database_url() -> Optional[str]:
    """Resolve DATABASE_URL or construct it from POSTGRES_* environment variables."""
    if os.getenv("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    db_name = os.getenv("POSTGRES_DB")
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT", "5432")
    if user and password and db_name and host:
        return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"
    return None


@dataclass(frozen=True)
class PredictionRecord:
    """Single prediction log record matching the `predictions` table."""

    request_id: str
    features: dict[str, Any]
    default_probability: float
    prediction: int
    model_name: str
    model_alias: str
    model_version: str
    latency_ms: float
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_db_params(self) -> dict[str, Any]:
        """Convert record into SQL bind parameters preserving raw values and nulls."""
        params: dict[str, Any] = {
            "request_id": self.request_id,
            "created_at": self.created_at,
            "default_probability": self.default_probability,
            "prediction": self.prediction,
            "model_name": self.model_name,
            "model_alias": self.model_alias,
            "model_version": self.model_version,
            "latency_ms": self.latency_ms,
        }
        for feature_name, db_col in FEATURE_TO_DB_COLUMN.items():
            params[db_col] = self.features.get(feature_name)
        return params


class PredictionLogger(Protocol):
    """Interface for logging prediction records."""

    mode: str

    def log_prediction(self, record: PredictionRecord) -> bool:
        """Persist a prediction record; never raises on storage failure."""
        ...

    def log_predictions_batch(self, records: list[PredictionRecord]) -> bool:
        """Persist multiple prediction records; never raises on storage failure."""
        ...

    def stats(self) -> dict[str, Any]:
        """Return logging counters and mode."""
        ...

    def close(self) -> None:
        """Release underlying connections if any."""
        ...


_INSERT_COLUMNS = [
    "request_id",
    "created_at",
    *[FEATURE_TO_DB_COLUMN[col] for col in FEATURE_COLUMNS],
    "default_probability",
    "prediction",
    "model_name",
    "model_alias",
    "model_version",
    "latency_ms",
]

INSERT_PREDICTION_SQL = text(
    f"""
    INSERT INTO predictions ({", ".join(_INSERT_COLUMNS)})
    VALUES ({", ".join(f":{col}" for col in _INSERT_COLUMNS)})
    ON CONFLICT (request_id) DO NOTHING
    """
)


class PostgresPredictionLogger:
    """SQLAlchemy pooled PostgreSQL prediction logger that never breaks serving."""

    def __init__(
        self,
        database_url: Optional[str] = None,
        mode: Optional[str] = None,
        pool_size: int = 10,
        max_overflow: int = 20,
    ) -> None:
        self.database_url = database_url if database_url is not None else build_database_url()
        self.mode = mode or get_logging_mode()
        self._lock = Lock()
        self._total_attempts = 0
        self._succeeded = 0
        self._failed = 0
        self._last_error: Optional[str] = None
        self._engine: Optional[Engine] = None

        if self.database_url and self.mode != "off":
            url = self.database_url
            if url.startswith("postgresql://"):
                url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
            self._engine = create_engine(
                url,
                pool_size=pool_size,
                max_overflow=max_overflow,
                pool_pre_ping=True,
                connect_args={"connect_timeout": 2},
            )

    def log_prediction(self, record: PredictionRecord) -> bool:
        """Insert a prediction row with ON CONFLICT DO NOTHING; swallow errors safely."""
        return self.log_predictions_batch([record])

    def log_predictions_batch(self, records: list[PredictionRecord]) -> bool:
        """Insert a batch of prediction rows with ON CONFLICT DO NOTHING; swallow errors safely."""
        if not records or self.mode == "off":
            return True

        n_records = len(records)
        with self._lock:
            self._total_attempts += n_records

        if self._engine is None:
            with self._lock:
                self._failed += n_records
                self._last_error = "DATABASE_URL is not configured"
            logger.warning("Skipping %d prediction log(s): DATABASE_URL is not configured", n_records)
            return False

        try:
            params = [rec.to_db_params() for rec in records]
            with self._engine.begin() as conn:
                conn.execute(INSERT_PREDICTION_SQL, params)
            with self._lock:
                self._succeeded += n_records
            return True
        except Exception as exc:
            with self._lock:
                self._failed += n_records
                self._last_error = str(exc)
            logger.warning("Failed to log %d prediction(s) to PostgreSQL: %s", n_records, exc)
            return False

    def stats(self) -> dict[str, Any]:
        """Return logging mode and write success/failure counts."""
        with self._lock:
            return {
                "mode": self.mode,
                "enabled": self._engine is not None and self.mode != "off",
                "total_attempts": self._total_attempts,
                "succeeded": self._succeeded,
                "failed": self._failed,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        """Dispose the SQLAlchemy connection pool."""
        if self._engine is not None:
            self._engine.dispose()

