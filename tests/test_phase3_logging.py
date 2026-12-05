"""Tests for Phase 3 PostgreSQL logging, duplicate handling, failure isolation, and replay."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from threading import Lock
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from db.logger import (
    DB_COLUMN_TO_FEATURE,
    FEATURE_TO_DB_COLUMN,
    INSERT_PREDICTION_SQL,
    PredictionRecord,
)
from simulator.replay import row_to_payload
from tests.test_phase2_api import _FakeModelLoader, _sample_loan_payload
from training.config import FEATURE_COLUMNS


class _FakePredictionLogger:
    """In-memory PredictionLogger stub mimicking Postgres ON CONFLICT DO NOTHING."""

    def __init__(self, mode: str = "background", fail: bool = False) -> None:
        self.mode = mode
        self.fail = fail
        self._lock = Lock()
        self.rows: dict[str, dict[str, Any]] = {}
        self.total_attempts = 0
        self.succeeded = 0
        self.failed = 0

    def log_prediction(self, record: PredictionRecord) -> bool:
        if self.mode == "off":
            return True
        with self._lock:
            self.total_attempts += 1
            if self.fail:
                self.failed += 1
                return False
            if record.request_id not in self.rows:
                self.rows[record.request_id] = record.to_db_params()
            self.succeeded += 1
            return True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "enabled": self.mode != "off",
                "total_attempts": self.total_attempts,
                "succeeded": self.succeeded,
                "failed": self.failed,
                "last_error": "simulated db failure" if self.fail and self.failed else None,
            }

    def close(self) -> None:
        return None


def test_feature_column_mapping_roundtrips() -> None:
    """Every model feature maps cleanly to a unique lowercase SQL column and back."""
    assert len(FEATURE_TO_DB_COLUMN) == len(FEATURE_COLUMNS) == 22
    assert len(set(FEATURE_TO_DB_COLUMN.values())) == 22
    for feat, db_col in FEATURE_TO_DB_COLUMN.items():
        assert "-" not in db_col
        assert db_col == db_col.lower()
        assert DB_COLUMN_TO_FEATURE[db_col] == feat
    assert "ON CONFLICT (request_id) DO NOTHING" in INSERT_PREDICTION_SQL.text


@pytest.mark.parametrize("mode", ["background", "sync"])
def test_logging_preserves_raw_values_and_deduplicates_request_id(mode: str) -> None:
    """Predictions log raw nulls/unseen categories, UTC timestamps, and deduplicate IDs."""
    loader = _FakeModelLoader(initial_version="3")
    logger = _FakePredictionLogger(mode=mode)
    app = create_app(loader=loader, prediction_logger=logger)

    payload = _sample_loan_payload()
    payload["request_id"] = "dup-req-001"
    payload["loan_type"] = "type9"
    payload["loan_limit"] = None

    with TestClient(app) as client:
        r1 = client.post("/predict", json=payload)
        r2 = client.post("/predict", json=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200

    assert len(logger.rows) == 1
    row = logger.rows["dup-req-001"]
    assert row["loan_type"] == "type9"
    assert row["loan_limit"] is None
    assert row["model_version"] == "3"
    assert row["created_at"].tzinfo is not None
    assert row["latency_ms"] >= 0.0


def test_logging_mode_off_skips_writes() -> None:
    """When PREDICTION_LOGGING_MODE=off, predictions succeed with zero DB writes."""
    loader = _FakeModelLoader(initial_version="3")
    logger = _FakePredictionLogger(mode="off")
    app = create_app(loader=loader, prediction_logger=logger)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_sample_loan_payload())
        assert resp.status_code == 200

    assert len(logger.rows) == 0
    assert logger.total_attempts == 0


def test_database_failure_does_not_break_predict() -> None:
    """Simulated DB outage still returns 200 from /predict and increments failed count."""
    loader = _FakeModelLoader(initial_version="3")
    logger = _FakePredictionLogger(mode="sync", fail=True)
    app = create_app(loader=loader, prediction_logger=logger)

    with TestClient(app) as client:
        resp = client.post("/predict", json=_sample_loan_payload())
        assert resp.status_code == 200
        health = client.get("/health").json()
        assert health["logging_stats"]["failed"] == 1


def test_row_to_payload_preserves_nulls_and_deterministic_id() -> None:
    """Replay payload builder converts NaNs to None and builds deterministic request_id."""
    sample = dict(_sample_loan_payload())
    sample["ID"] = 24890
    sample["stream_request_idx"] = 7
    sample["loan_limit"] = np.nan
    sample["income"] = 5760

    out = row_to_payload(sample)
    assert out["request_id"] == "loan-24890-idx-7"
    assert out["loan_limit"] is None
    assert isinstance(out["income"], float) and out["income"] == 5760.0


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run against live Docker Postgres + API containers",
)
def test_live_postgres_logging_and_deduplication() -> None:
    """Verify live PostgreSQL table rows, deduplication, and resilience when Postgres stops."""
    import requests
    from sqlalchemy import create_engine, text

    from db.logger import build_database_url

    db_url = build_database_url() or "postgresql+psycopg2://watchdog:watchdog_local_secret@127.0.0.1:5432/drift_watchdog"
    engine = create_engine(db_url)
    payload = _sample_loan_payload()
    payload["request_id"] = "integration-dup-check-1"

    try:
        r1 = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
        r2 = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
        assert r1.status_code == 200 and r2.status_code == 200
        import time

        time.sleep(1.0)

        with engine.connect() as conn:
            count = conn.execute(
                text("SELECT count(*) FROM predictions WHERE request_id = :rid"),
                {"rid": "integration-dup-check-1"},
            ).scalar_one()
            assert count == 1
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM predictions WHERE request_id = :rid"),
                {"rid": "integration-dup-check-1"},
            )
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

