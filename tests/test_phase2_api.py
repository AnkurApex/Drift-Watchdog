"""Unit and integration tests for Phase 2 FastAPI serving, validation, and reload."""

from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_loader import LoadedModelState, ModelRegistryLoader
from db.logger import PostgresPredictionLogger
from training.config import CHAMPION_ALIAS, FEATURE_COLUMNS, REGISTERED_MODEL_NAME


def _sample_loan_payload() -> dict:
    """Self-contained 22-feature loan payload (no dataset file or Docker needed)."""
    return {
        "loan_amount": 296500.0,
        "term": 360.0,
        "property_value": 418000.0,
        "income": 5760.0,
        "Credit_Score": 710.0,
        "LTV": 70.93,
        "dtir1": 38.0,
        "loan_limit": "cf",
        "approv_in_adv": "nopre",
        "loan_type": "type1",
        "loan_purpose": "p1",
        "Credit_Worthiness": "l1",
        "open_credit": "nopc",
        "business_or_commercial": "nob/c",
        "Neg_ammortization": "not_neg",
        "interest_only": "not_int",
        "occupancy_type": "pr",
        "total_units": "1U",
        "credit_type": "EXP",
        "co-applicant_credit_type": "CIB",
        "submission_of_application": "to_inst",
        "Region": "south",
    }


class _FakeBinaryModel:
    """Minimal deterministic sklearn-like classifier for mocked API tests."""

    def __init__(self, default_prob: float) -> None:
        self.default_prob = default_prob

    def predict_proba(self, frame) -> np.ndarray:
        assert list(frame.columns) == FEATURE_COLUMNS
        n = len(frame)
        return np.tile([1.0 - self.default_prob, self.default_prob], (n, 1))


class _FakeModelLoader(ModelRegistryLoader):
    """In-memory ModelRegistryLoader stub that simulates MLflow alias swaps."""

    def __init__(self, initial_version: str = "3", fail_load: bool = False) -> None:
        super().__init__(
            tracking_uri="http://mock-mlflow:5000",
            model_name=REGISTERED_MODEL_NAME,
            model_alias=CHAMPION_ALIAS,
        )
        self.active_version = initial_version
        self.fail_load = fail_load
        self._models = {
            "2": (_FakeBinaryModel(0.62), "run-v2"),
            "3": (_FakeBinaryModel(0.31), "run-v3"),
        }

    def load(self) -> LoadedModelState:
        with self._reload_lock:
            if self.fail_load:
                err = RuntimeError("Mock MLflow registry unavailable")
                with self._state_lock:
                    self._last_error = str(err)
                raise err
            fake_model, run_id = self._models[self.active_version]
            new_state = LoadedModelState(
                model=fake_model,
                model_name=self.model_name,
                model_alias=self.model_alias,
                model_version=self.active_version,
                run_id=run_id,
                loaded_at=datetime.now(timezone.utc).isoformat(),
            )
            with self._state_lock:
                self._state = new_state
                self._last_error = None
            return new_state


def test_health_predict_request_id_and_reload_mocked() -> None:
    """Verify /health, /predict, request_id, unseen categories, nulls, 422s, and /reload auth."""
    loader = _FakeModelLoader(initial_version="3")
    app = create_app(
        loader=loader,
        prediction_logger=PostgresPredictionLogger(mode="off"),
        admin_token="test-admin-token",
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["model_version"] == "3"

        # 1. Auto-generated UUID request_id when omitted; 0.31 < 0.5 -> prediction 0
        payload = _sample_loan_payload()
        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        uuid.UUID(body["request_id"])
        assert body["default_probability"] == pytest.approx(0.31, abs=1e-6)
        assert body["prediction"] == 0
        assert body["model_version"] == "3"

        # 2. Caller-provided request_id is echoed back
        custom_payload = dict(payload, request_id="loan-24890-idx-0")
        custom_resp = client.post("/predict", json=custom_payload)
        assert custom_resp.status_code == 200
        assert custom_resp.json()["request_id"] == "loan-24890-idx-0"

        # 3. Unseen category passes validation (no Literal lock-in)
        unseen_cat = dict(payload, loan_type="type9")
        assert client.post("/predict", json=unseen_cat).status_code == 200

        # 4. Nullable categorical fields accept null/None
        nullable_payload = dict(
            payload,
            loan_limit=None,
            approv_in_adv=None,
            loan_purpose=None,
            Neg_ammortization=None,
        )
        assert client.post("/predict", json=nullable_payload).status_code == 200

        # 5. Missing required field, invalid numeric bound, and extra field -> 422
        missing_payload = dict(payload)
        missing_payload.pop("income")
        bad_missing = client.post("/predict", json=missing_payload)
        assert bad_missing.status_code == 422
        assert any("income" in str(err["loc"]) for err in bad_missing.json()["detail"])

        assert client.post("/predict", json=dict(payload, income=-10.0)).status_code == 422
        assert client.post("/predict", json=dict(payload, unknown_col="x")).status_code == 422

        # 6. /reload requires X-Admin-Token matching ADMIN_TOKEN -> 401 when missing/wrong
        loader.active_version = "2"
        missing_tok_resp = client.post("/reload")
        assert missing_tok_resp.status_code == 401

        wrong_tok_resp = client.post("/reload", headers={"X-Admin-Token": "wrong-token"})
        assert wrong_tok_resp.status_code == 401

        # Valid X-Admin-Token reloads to v2 (prob=0.62 -> prediction 1)
        reload_resp = client.post("/reload", headers={"X-Admin-Token": "test-admin-token"})
        assert reload_resp.status_code == 200
        assert reload_resp.json()["previous_version"] == "3"
        assert reload_resp.json()["current_version"] == "2"

        assert client.get("/health").json()["model_version"] == "2"
        pred_v2 = client.post("/predict", json=payload).json()
        assert pred_v2["model_version"] == "2"
        assert pred_v2["prediction"] == 1


def test_degraded_state_when_model_unavailable() -> None:
    """API starts in degraded mode when MLflow has no registered model yet."""
    loader = _FakeModelLoader(fail_load=True)
    app = create_app(loader=loader, prediction_logger=PostgresPredictionLogger(mode="off"))
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "degraded"

        pred_resp = client.post("/predict", json=_sample_loan_payload())
        assert pred_resp.status_code == 503


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run against live Docker MLflow + API containers",
)
def test_live_docker_reload_and_predict() -> None:
    """Integration check against running Docker containers on :5000 and :8000."""
    import requests
    from mlflow import MlflowClient

    from training.rollback import admin_headers

    client_mlflow = MlflowClient(tracking_uri="http://127.0.0.1:5000")
    orig = str(client_mlflow.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version)
    payload = _sample_loan_payload()
    headers = admin_headers()
    try:
        assert requests.get("http://127.0.0.1:8000/health", timeout=10).json()["model_version"] == orig
        resp = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=10)
        assert resp.status_code == 200
        uuid.UUID(resp.json()["request_id"])

        assert requests.post("http://127.0.0.1:8000/reload", timeout=10).status_code == 401

        target = "2" if orig != "2" else "1"
        client_mlflow.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, target)
        reload_resp = requests.post("http://127.0.0.1:8000/reload", headers=headers, timeout=30)
        assert reload_resp.status_code == 200
        assert reload_resp.json()["current_version"] == target
        assert requests.get("http://127.0.0.1:8000/health", timeout=10).json()["model_version"] == target
    finally:
        client_mlflow.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, orig)
        requests.post("http://127.0.0.1:8000/reload", headers=headers, timeout=30)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
