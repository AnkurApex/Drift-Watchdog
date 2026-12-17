"""Offline unit, FastAPI, AppTest, and live integration tests for Phase 9 simulator."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests
import streamlit as st
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine, text
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import simulator.service as sim_service
from simulator.transforms import (
    SCENARIO_PRESETS,
    apply_concept_drift_labels,
    build_scenario_rows,
    compute_effective_multipliers,
)
from tests.test_phase8_dashboard import _create_sqlite_schema
from training.config import (
    BASELINE_TAG_KEY,
    BASELINE_TAG_VALUE,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    REGISTERED_MODEL_NAME,
    SIMULATION_SOURCE_VALUE,
    SOURCE_TAG_KEY,
    TARGET_COLUMN,
)


def _sample_pool_df(n: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n):
        row: dict[str, object] = {
            ID_COLUMN: 100000 + i,
            "stream_request_idx": i,
            "loan_amount": 200000.0 + i * 1000.0,
            "term": 360.0,
            "property_value": 300000.0,
            "income": np.nan if i == 0 else 5000.0 + i * 100.0,
            "Credit_Score": 710.0,
            "LTV": np.nan if i == 1 else (60.0 if i % 2 == 0 else 85.0),
            "dtir1": 35.0,
            TARGET_COLUMN: i % 2,
        }
        for col in FEATURE_COLUMNS:
            if col not in row:
                row[col] = "cat_a"
        rows.append(row)
    return pd.DataFrame(rows)


def test_income_multiplier_exact_and_preserves_nulls() -> None:
    pool_df = _sample_pool_df(20)
    spec = SCENARIO_PRESETS["harmless"]
    payloads, _ = build_scenario_rows(
        pool_df=pool_df,
        spec=spec,
        total_rows=20,
        shift_mode="sudden",
        seed=42,
    )
    by_id = {f"sim-loan-{int(r[ID_COLUMN])}-idx-{int(r['stream_request_idx'])}": r for _, r in pool_df.iterrows()}

    for p in payloads:
        base_req = p["request_id"].split("-seq-")[0]
        src = by_id[base_req]
        if pd.isna(src["income"]):
            assert p["income"] is None
        else:
            assert p["income"] == pytest.approx(round(float(src["income"]) * 2.5, 2))
        assert p["loan_amount"] == pytest.approx(float(src["loan_amount"]))


def test_concept_drift_only_touches_chosen_segment() -> None:
    pool_df = _sample_pool_df(40)
    flipped = apply_concept_drift_labels(
        pool_df,
        ltv_cutoff=75.0,
        flip_prob=1.0,
        shift_mode="sudden",
        seed=7,
    )
    orig = pool_df[TARGET_COLUMN].astype(int).to_numpy()
    ltv = pd.to_numeric(pool_df["LTV"], errors="coerce").to_numpy()

    outside = (~np.isfinite(ltv)) | (ltv <= 75.0)
    inside = np.isfinite(ltv) & (ltv > 75.0)
    assert np.array_equal(flipped[outside], orig[outside])
    assert np.array_equal(flipped[inside], 1 - orig[inside])

    # Confirm concept scenario keeps all input features unchanged
    payloads, _ = build_scenario_rows(
        pool_df=pool_df,
        spec=SCENARIO_PRESETS["concept"],
        total_rows=10,
        shift_mode="sudden",
        seed=42,
    )
    by_id = {f"sim-loan-{int(r[ID_COLUMN])}-idx-{int(r['stream_request_idx'])}": r for _, r in pool_df.iterrows()}
    for p in payloads:
        src = by_id[p["request_id"].split("-seq-")[0]]
        if not pd.isna(src["income"]):
            assert p["income"] == pytest.approx(float(src["income"]))
        if not pd.isna(src["LTV"]):
            assert p["LTV"] == pytest.approx(float(src["LTV"]))


def test_gradual_ramp_is_monotonic() -> None:
    n = 20
    inc_vals, amt_vals, ltv_vals = [], [], []
    for idx in range(n):
        inc, amt, ltv = compute_effective_multipliers(
            row_index=idx,
            total_rows=n,
            income_multiplier=1.8,
            loan_amount_multiplier=1.6,
            ltv_multiplier=1.4,
            shift_mode="gradual",
        )
        inc_vals.append(inc)
        amt_vals.append(amt)
        ltv_vals.append(ltv)

    assert (inc_vals[0], amt_vals[0], ltv_vals[0]) == pytest.approx((1.0, 1.0, 1.0))
    assert (inc_vals[-1], amt_vals[-1], ltv_vals[-1]) == pytest.approx((1.8, 1.6, 1.4))
    assert all(inc_vals[i] <= inc_vals[i + 1] for i in range(n - 1))
    assert all(amt_vals[i] <= amt_vals[i + 1] for i in range(n - 1))
    assert all(ltv_vals[i] <= ltv_vals[i + 1] for i in range(n - 1))


def test_demo_mode_false_disables_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    client = TestClient(sim_service.app)

    status_resp = client.get("/simulate/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["demo_mode"] is False

    sim_resp = client.post("/simulate", json={"scenario": "harmful"})
    assert sim_resp.status_code == 403

    reset_resp = client.post("/reset")
    assert reset_resp.status_code == 403


def test_second_simulate_returns_409_while_running(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("SIMULATE_COOLDOWN_SECONDS", "0")

    sim_service._update_state(
        running=True,
        stage="replaying",
        scenario="harmful",
        progress_rows=500,
        total_rows=5000,
        finished_at=None,
    )
    try:
        client = TestClient(sim_service.app)
        resp = client.post("/simulate", json={"scenario": "harmless"})
        assert resp.status_code == 409
    finally:
        sim_service._update_state(running=False, stage="idle", finished_at=None)


def test_reset_restores_db_aliases_and_reload_three_times(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    db_file = tmp_path / "reset_test.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_engine(db_url)
    _create_sqlite_schema(engine)
    engine.dispose()

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("reset-unit")
    with mlflow.start_run():
        X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]])
        y = np.array([0, 1, 0, 1])
        clf = LogisticRegression().fit(X, y)
        for _ in range(3):
            mlflow.sklearn.log_model(
                clf,
                name="model",
                pip_requirements=["scikit-learn"],
                registered_model_name=REGISTERED_MODEL_NAME,
            )

    ml_client = MlflowClient(tracking_uri=tracking_uri)
    ml_client.set_model_version_tag(REGISTERED_MODEL_NAME, "3", BASELINE_TAG_KEY, BASELINE_TAG_VALUE)

    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("DRIFT_REPORTS_DIR", str(reports_dir))

    client = TestClient(sim_service.app)
    for cycle in range(3):
        with mlflow.start_run():
            sim_info = mlflow.sklearn.log_model(
                clf,
                name="model",
                pip_requirements=["scikit-learn"],
                registered_model_name=REGISTERED_MODEL_NAME,
            )
        sim_ver = str(sim_info.registered_model_version)
        ml_client.set_model_version_tag(REGISTERED_MODEL_NAME, sim_ver, SOURCE_TAG_KEY, SIMULATION_SOURCE_VALUE)

        eng = create_engine(db_url)
        with eng.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO predictions (
                        request_id, created_at, default_probability, prediction,
                        model_name, model_alias, model_version, latency_ms
                    ) VALUES (:rid, '2026-12-06 12:00:00', 0.3, 0, 'loan-default-model', 'champion', :ver, 10.0)
                    """
                ),
                {"rid": f"req-{cycle}", "ver": sim_ver},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO model_events (created_at, event_type, champion_version, challenger_version)
                    VALUES ('2026-12-06 12:00:00', 'promoted', :ver, :ver)
                    """
                ),
                {"ver": sim_ver},
            )
        eng.dispose()

        (reports_dir / f"drift_report_{cycle}.html").write_text("<html></html>", encoding="utf-8")
        ml_client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, sim_ver)
        ml_client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHALLENGER_ALIAS, "2")

        with patch("simulator.service.reload_and_verify_api", return_value=(True, "ok")) as mock_reload:
            resp = client.post("/reset")
            assert resp.status_code == 200
            body = resp.json()
            assert body["champion_version"] == "3"
            assert body["challenger_version"] is None
            assert body["deleted_simulation_versions"] == [sim_ver]
            mock_reload.assert_called_once()

        assert str(ml_client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version) == "3"
        with pytest.raises(Exception):
            ml_client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHALLENGER_ALIAS)
        remaining_versions = sorted(
            str(mv.version) for mv in ml_client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        )
        assert remaining_versions == ["1", "2", "3"]

        eng = create_engine(db_url)
        with eng.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM predictions")).scalar_one() == 0
            assert conn.execute(text("SELECT count(*) FROM model_events")).scalar_one() == 0
        eng.dispose()
        assert list(reports_dir.glob("drift_report_*.html")) == []


def test_dashboard_apptest_with_demo_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_db = tmp_path / "demo_ui.db"
    eng = create_engine(f"sqlite:///{empty_db}")
    _create_sqlite_schema(eng)
    eng.dispose()

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    fake_reg = {
        "champion_version": "3",
        "challenger_version": None,
        "mlflow_error": None,
        "api_status": "ok",
        "api_model_version": "3",
        "api_error": None,
    }
    fake_sim_running = {
        "demo_mode": True,
        "running": True,
        "reachable": True,
        "scenario": "harmful",
        "shift_mode": "sudden",
        "stage": "replaying",
        "progress_rows": 1500,
        "total_rows": 5000,
        "labels_released": 1000,
        "drift_detected": True,
        "perf_degraded": False,
        "alert_fired": True,
        "alert_id": 1,
        "retrain_attempts": 0,
        "decision": None,
        "decision_metrics": None,
        "cooldown_remaining_s": 0.0,
        "elapsed_s": 8.4,
        "error": None,
    }

    monkeypatch.setenv("DASHBOARD_DATABASE_URL", f"sqlite:///{empty_db}")
    monkeypatch.setenv("DRIFT_REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("DEMO_MODE", "true")

    with (
        patch("dashboard.mlflow_info.fetch_registry_and_api_status", return_value=fake_reg),
        patch("dashboard.simulator_client.fetch_simulation_status", return_value=fake_sim_running),
    ):
        st.cache_data.clear()
        st.cache_resource.clear()
        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=15)
        at.run()
        assert not at.exception
        assert any("Simulated drift demo mode active" in w.value for w in at.warning)
        run_btn = next(b for b in at.button if b.label == "Run simulation")
        reset_btn = next(b for b in at.button if b.label.startswith("Reset"))
        assert run_btn.disabled is True
        assert reset_btn.disabled is True


def _poll_simulation_until_done(base_url: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = requests.get(f"{base_url}/simulate/status", timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        if not data["running"] and data["stage"] in {"completed", "failed", "idle"}:
            return data
        time.sleep(1.5)
    raise TimeoutError(f"Simulation did not finish within {timeout_s}s.")


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run live Phase 9 simulator scenarios",
)
def test_live_simulator_three_scenarios_and_reset() -> None:
    sim_url = os.getenv("SIMULATOR_URL", "http://127.0.0.1:8001").rstrip("/")
    db_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://watchdog:watchdog_local_secret@127.0.0.1:5432/drift_watchdog",
    )

    # 1. Reset -> Harmless (rejected)
    assert requests.post(f"{sim_url}/reset", timeout=35.0).status_code == 200
    r_harmless = requests.post(f"{sim_url}/simulate", json={"scenario": "harmless", "seed": 101}, timeout=10.0)
    assert r_harmless.status_code == 202
    res_harmless = _poll_simulation_until_done(sim_url, timeout_s=240.0)
    assert res_harmless["stage"] == "completed", res_harmless
    assert res_harmless["alert_fired"] is True
    assert res_harmless["decision"] == "rejected"

    # 2. Reset -> Concept (perf_degraded with 0 drifted features)
    assert requests.post(f"{sim_url}/reset", timeout=35.0).status_code == 200
    r_concept = requests.post(f"{sim_url}/simulate", json={"scenario": "concept", "seed": 202}, timeout=10.0)
    assert r_concept.status_code == 202
    res_concept = _poll_simulation_until_done(sim_url, timeout_s=240.0)
    assert res_concept["stage"] == "completed", res_concept
    assert res_concept["perf_degraded"] is True
    assert res_concept["alert_fired"] is True
    eng = create_engine(db_url)
    try:
        with eng.connect() as conn:
            rule_triggers = conn.execute(
                text("SELECT count(*) FROM drift_runs WHERE rule_triggered = true")
            ).scalar_one()
            assert int(rule_triggers) == 0
            alert_row = conn.execute(
                text(
                    """
                    SELECT a.rule_name, a.weighted_drift, d.drifted_features_count
                    FROM alerts a
                    JOIN drift_runs d ON d.run_id = a.run_id
                    ORDER BY a.alert_id ASC
                    LIMIT 1
                    """
                )
            ).mappings().first()
            assert alert_row is not None
            assert alert_row["rule_name"] == "rolling_performance_guard"
            assert float(alert_row["weighted_drift"]) == pytest.approx(0.0)
            assert int(alert_row["drifted_features_count"]) == 0
    finally:
        eng.dispose()

    # 3. Reset -> Harmful (promoted under ~60-90s)
    assert requests.post(f"{sim_url}/reset", timeout=35.0).status_code == 200
    r_harmful = requests.post(f"{sim_url}/simulate", json={"scenario": "harmful", "seed": 303}, timeout=10.0)
    assert r_harmful.status_code == 202
    res_harmful = _poll_simulation_until_done(sim_url, timeout_s=300.0)
    assert res_harmful["stage"] == "completed", res_harmful
    assert res_harmful["decision"] == "promoted"

    # 4. Final reset returns baseline model on /health
    from mlflow import MlflowClient

    from training.bootstrap import find_baseline_version

    ml_client = MlflowClient(tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    expected_baseline = find_baseline_version(ml_client, REGISTERED_MODEL_NAME)
    assert expected_baseline is not None
    reset_final = requests.post(f"{sim_url}/reset", timeout=35.0)
    assert reset_final.status_code == 200
    assert reset_final.json()["champion_version"] == expected_baseline
    health = requests.get("http://127.0.0.1:8000/health", timeout=10.0).json()
    assert str(health["model_version"]) == expected_baseline

