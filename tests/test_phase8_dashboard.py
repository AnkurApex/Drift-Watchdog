"""Offline, AppTest, 50k-row performance, and live integration tests for Phase 8 dashboard."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import requests
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import ProgrammingError
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.charts import (
    build_drift_chart,
    build_feature_drift_bar,
    build_latency_chart,
    build_predicted_default_rate_chart,
    build_rolling_perf_chart,
    build_traffic_chart,
)
from dashboard.queries import (
    query_drift_runs,
    query_events_timeline,
    query_latest_feature_drift,
    query_latency_per_minute,
    query_predicted_default_rate,
    query_status_summary,
    query_traffic_per_minute,
    query_traffic_totals,
)


def _create_sqlite_schema(engine: Engine) -> None:
    ddl_statements = [
        """
        CREATE TABLE predictions (
            request_id TEXT PRIMARY KEY,
            created_at TIMESTAMP NOT NULL,
            loan_amount REAL,
            term REAL,
            property_value REAL,
            income REAL,
            credit_score REAL,
            ltv REAL,
            dtir1 REAL,
            loan_limit TEXT,
            approv_in_adv TEXT,
            loan_type TEXT,
            loan_purpose TEXT,
            credit_worthiness TEXT,
            open_credit TEXT,
            business_or_commercial TEXT,
            neg_ammortization TEXT,
            interest_only TEXT,
            occupancy_type TEXT,
            total_units TEXT,
            credit_type TEXT,
            co_applicant_credit_type TEXT,
            submission_of_application TEXT,
            region TEXT,
            default_probability REAL NOT NULL,
            prediction INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            model_alias TEXT NOT NULL,
            model_version TEXT NOT NULL,
            latency_ms REAL NOT NULL
        )
        """,
        """
        CREATE TABLE labels (
            request_id TEXT PRIMARY KEY,
            true_label INTEGER NOT NULL,
            received_at TIMESTAMP
        )
        """,
        """
        CREATE TABLE drift_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at TIMESTAMP NOT NULL,
            window_start TIMESTAMP NOT NULL,
            window_end TIMESTAMP NOT NULL,
            row_count INTEGER NOT NULL,
            model_version TEXT NOT NULL,
            drifted_features_count INTEGER NOT NULL,
            drifted_features_share REAL NOT NULL,
            prediction_drift_score REAL,
            prediction_drifted INTEGER,
            weighted_drift REAL NOT NULL DEFAULT 0.0,
            single_window_triggered INTEGER NOT NULL DEFAULT 0,
            consecutive_count INTEGER NOT NULL DEFAULT 0,
            rule_triggered INTEGER NOT NULL DEFAULT 0,
            rule_name TEXT NOT NULL DEFAULT '',
            rolling_labelled_count INTEGER NOT NULL DEFAULT 0,
            rolling_auc REAL,
            rolling_f1 REAL,
            perf_degraded INTEGER NOT NULL DEFAULT 0,
            report_path TEXT NOT NULL
        )
        """,
        """
        CREATE TABLE feature_drift_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            feature_name TEXT NOT NULL,
            feature_type TEXT NOT NULL,
            stat_method TEXT NOT NULL,
            threshold REAL NOT NULL,
            drift_score REAL NOT NULL,
            drifted INTEGER NOT NULL
        )
        """,
        """
        CREATE TABLE alerts (
            alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP NOT NULL,
            run_id INTEGER,
            episode_id INTEGER NOT NULL,
            rule_name TEXT NOT NULL,
            weighted_drift REAL,
            top_features TEXT,
            window_start TIMESTAMP,
            window_end TIMESTAMP,
            report_path TEXT,
            sent INTEGER NOT NULL DEFAULT 0,
            send_error TEXT
        )
        """,
        """
        CREATE TABLE model_events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP NOT NULL,
            event_type TEXT NOT NULL,
            reason TEXT,
            champion_version TEXT,
            challenger_version TEXT,
            metrics TEXT,
            alert_id INTEGER
        )
        """,
    ]
    with engine.begin() as conn:
        for stmt in ddl_statements:
            conn.execute(text(stmt))


def _seed_sample_data(engine: Engine) -> None:
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    pred_rows = []
    for i in range(1200):
        ts = now - timedelta(minutes=25) + timedelta(seconds=i)
        version = "3" if i < 900 else "9"
        pred = 1 if (i % 4 == 0) else 0
        prob = 0.72 if pred else 0.14
        pred_rows.append(
            {
                "request_id": f"req-{i}",
                "created_at": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "default_probability": prob,
                "prediction": pred,
                "model_name": "loan-default-xgb",
                "model_alias": "champion",
                "model_version": version,
                "latency_ms": 12.0 + (i % 7),
            }
        )

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO predictions (
                    request_id, created_at, default_probability, prediction,
                    model_name, model_alias, model_version, latency_ms
                ) VALUES (
                    :request_id, :created_at, :default_probability, :prediction,
                    :model_name, :model_alias, :model_version, :latency_ms
                )
                """
            ),
            pred_rows,
        )

        for idx in range(3):
            run_ts = now - timedelta(minutes=20 - idx * 6)
            triggered = 1 if idx == 2 else 0
            conn.execute(
                text(
                    """
                    INSERT INTO drift_runs (
                        run_at, window_start, window_end, row_count, model_version,
                        drifted_features_count, drifted_features_share,
                        prediction_drift_score, prediction_drifted, weighted_drift,
                        single_window_triggered, consecutive_count, rule_triggered, rule_name,
                        rolling_labelled_count, rolling_auc, rolling_f1, perf_degraded, report_path
                    ) VALUES (
                        :run_at, :wstart, :wend, 500, :ver,
                        :dfc, :dfs, :pds, :pdr, :wd,
                        :swt, :cc, :rt, 'weighted_0.015_t0.10_M3',
                        800, :rauc, :rf1, :pdg, '/reports/sample_report.html'
                    )
                    """
                ),
                {
                    "run_at": run_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "wstart": (run_ts - timedelta(minutes=5)).strftime("%Y-%m-%d %H:%M:%S"),
                    "wend": run_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "ver": "3" if idx < 2 else "9",
                    "dfc": 0 if idx == 0 else 3,
                    "dfs": 0.0 if idx == 0 else 3 / 22.0,
                    "pds": 0.02 if idx == 0 else 0.14,
                    "pdr": 0 if idx == 0 else 1,
                    "wd": 0.002 if idx == 0 else 0.048,
                    "swt": 0 if idx == 0 else 1,
                    "cc": 0 if idx == 0 else idx,
                    "rt": triggered,
                    "rauc": 0.80 if idx == 0 else 0.74,
                    "rf1": 0.49 if idx == 0 else 0.41,
                    "pdg": 0 if idx == 0 else 1,
                },
            )

        feat_rows = [
            (3, "income", "numeric", "wasserstein", 0.10, 0.42, 1),
            (3, "loan_amount", "numeric", "wasserstein", 0.10, 0.35, 1),
            (3, "ltv", "numeric", "wasserstein", 0.10, 0.24, 1),
            (3, "region", "categorical", "jensenshannon", 0.10, 0.03, 0),
        ]
        for rid, fname, ftype, method, thresh, score, drifted in feat_rows:
            conn.execute(
                text(
                    """
                    INSERT INTO feature_drift_scores (
                        run_id, feature_name, feature_type, stat_method, threshold, drift_score, drifted
                    ) VALUES (:rid, :fname, :ftype, :method, :thresh, :score, :drifted)
                    """
                ),
                {
                    "rid": rid,
                    "fname": fname,
                    "ftype": ftype,
                    "method": method,
                    "thresh": thresh,
                    "score": score,
                    "drifted": drifted,
                },
            )

        alert_ts = now - timedelta(minutes=8)
        conn.execute(
            text(
                """
                INSERT INTO alerts (
                    created_at, run_id, episode_id, rule_name, weighted_drift,
                    top_features, window_start, window_end, report_path, sent, send_error
                ) VALUES (
                    :ts, 3, 1, 'weighted_0.015_t0.10_M3', 0.048,
                    :tf, :ts, :ts, '/reports/sample_report.html', 1, NULL
                )
                """
            ),
            {
                "ts": alert_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "tf": json.dumps([{"feature": "income", "score": 0.42}]),
            },
        )

        promo_ts = now - timedelta(minutes=4)
        conn.execute(
            text(
                """
                INSERT INTO model_events (
                    created_at, event_type, reason, champion_version, challenger_version, metrics, alert_id
                ) VALUES (
                    :ts, 'promoted', 'Passed promotion gate', '9', '9', :m, 1
                )
                """
            ),
            {
                "ts": promo_ts.strftime("%Y-%m-%d %H:%M:%S"),
                "m": json.dumps({"f1_diff": 0.093, "ci_low": 0.036, "ci_high": 0.153}),
            },
        )


def test_app_has_no_raw_sql() -> None:
    app_src = (PROJECT_ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    forbidden_patterns = [
        r"\bSELECT\s+.+\s+FROM\b",
        r"\bINSERT\s+INTO\b",
        r"\bUPDATE\s+\w+\s+SET\b",
        r"\bDELETE\s+FROM\b",
    ]
    for pattern in forbidden_patterns:
        assert re.search(pattern, app_src, flags=re.IGNORECASE) is None


def test_queries_and_charts_on_empty_tables(tmp_path: Path) -> None:
    st.cache_data.clear()
    db_file = tmp_path / "empty.db"
    engine = create_engine(f"sqlite:///{db_file}")
    _create_sqlite_schema(engine)

    try:
        traffic = query_traffic_per_minute(engine, hours=2)
        totals = query_traffic_totals(engine, hours=2)
        latency = query_latency_per_minute(engine, hours=2)
        drifts = query_drift_runs(engine)
        feat = query_latest_feature_drift(engine)
        pred_rate = query_predicted_default_rate(engine)
        events = query_events_timeline(engine)
        status = query_status_summary(engine)

        assert traffic.empty and list(traffic.columns) == ["ts", "ts_ist", "n"]
        assert int(totals.iloc[0]["total_requests"]) == 0
        assert latency.empty and list(latency.columns) == ["ts", "ts_ist", "model_version", "p50", "p95"]
        assert drifts.empty
        assert feat.empty
        assert pred_rate.empty
        assert events.empty
        assert bool(status.iloc[0]["open_episode"]) is False
        assert status.iloc[0]["last_transition_type"] == "none"

        for fig in [
            build_traffic_chart(traffic, events),
            build_latency_chart(latency, events),
            build_drift_chart(drifts, events),
            build_feature_drift_bar(feat),
            build_rolling_perf_chart(drifts, events),
            build_predicted_default_rate_chart(pred_rate, events),
        ]:
            assert len(fig.layout.annotations) >= 1
            assert "No data yet" in fig.layout.annotations[0].text
    finally:
        engine.dispose()


def test_queries_and_charts_on_populated_fixture(tmp_path: Path) -> None:
    st.cache_data.clear()
    db_file = tmp_path / "populated.db"
    engine = create_engine(f"sqlite:///{db_file}")
    _create_sqlite_schema(engine)
    _seed_sample_data(engine)

    try:
        totals = query_traffic_totals(engine, hours=2)
        traffic = query_traffic_per_minute(engine, hours=2)
        latency = query_latency_per_minute(engine, hours=2)
        drifts = query_drift_runs(engine)
        feat = query_latest_feature_drift(engine)
        pred_rate = query_predicted_default_rate(engine, block_size=500, max_rows=50000)
        events = query_events_timeline(engine)
        status = query_status_summary(engine)

        assert int(totals.iloc[0]["total_requests"]) == 1200
        assert not traffic.empty and traffic["n"].sum() == 1200
        assert set(latency["model_version"].astype(str)) == {"3", "9"}
        assert len(drifts) == 3
        assert len(feat) == 4 and set(feat[feat["drifted"]]["feature_name"]) == {"income", "loan_amount", "ltv"}
        assert len(pred_rate) == 3
        assert set(events["event_type"]) == {"alert", "promoted"}
        assert status.iloc[0]["last_transition_type"] == "promoted"

        fig_traffic = build_traffic_chart(traffic, events)
        fig_latency = build_latency_chart(latency, events)
        fig_drift = build_drift_chart(drifts, events)
        fig_feat = build_feature_drift_bar(feat)
        fig_perf = build_rolling_perf_chart(drifts, events)
        fig_rate = build_predicted_default_rate_chart(pred_rate, events)

        assert len(fig_traffic.data) == 1
        assert len(fig_latency.data) == 4  # p50 + p95 for v3 and v9
        assert len(fig_drift.data) >= 4
        assert len(fig_feat.data) == 1
        assert len(fig_perf.data) == 2
        assert len(fig_rate.data) == 1

        # Verify event vertical lines were added across time-series charts
        for ts_fig in (fig_traffic, fig_latency, fig_drift, fig_perf, fig_rate):
            assert len(ts_fig.layout.shapes) >= 2
    finally:
        engine.dispose()


def test_streamlit_apptest_empty_and_populated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_db = tmp_path / "apptest_empty.db"
    eng_empty = create_engine(f"sqlite:///{empty_db}")
    _create_sqlite_schema(eng_empty)
    eng_empty.dispose()

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    fake_status = {
        "champion_version": "3",
        "challenger_version": None,
        "mlflow_error": None,
        "api_status": "ok",
        "api_model_version": "3",
        "api_error": None,
    }

    monkeypatch.setenv("DASHBOARD_DATABASE_URL", f"sqlite:///{empty_db}")
    monkeypatch.setenv("DRIFT_REPORTS_DIR", str(reports_dir))

    with patch("dashboard.mlflow_info.fetch_registry_and_api_status", return_value=fake_status):
        st.cache_data.clear()
        st.cache_resource.clear()
        at_empty = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=15)
        at_empty.run()
        assert not at_empty.exception
        metric_values = {m.label: m.value for m in at_empty.metric}
        assert metric_values["Champion (@champion)"] == "v3"
        assert metric_values["API Health"] == "OK"
        assert metric_values["Open Drift Episode"] == "No"
        assert any("No Evidently HTML reports" in box.value for box in at_empty.info)

    pop_db = tmp_path / "apptest_pop.db"
    eng_pop = create_engine(f"sqlite:///{pop_db}")
    _create_sqlite_schema(eng_pop)
    _seed_sample_data(eng_pop)
    eng_pop.dispose()

    report_file = reports_dir / "drift_report_sample.html"
    report_file.write_text("<html><body><h1>Sample Drift Report</h1></body></html>", encoding="utf-8")

    monkeypatch.setenv("DASHBOARD_DATABASE_URL", f"sqlite:///{pop_db}")
    with patch("dashboard.mlflow_info.fetch_registry_and_api_status", return_value=fake_status):
        st.cache_data.clear()
        st.cache_resource.clear()
        at_pop = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=15)
        at_pop.run()
        assert not at_pop.exception
        assert len(at_pop.dataframe) == 1
        assert len(at_pop.dataframe[0].value) == 2


def test_50k_prediction_query_performance(tmp_path: Path) -> None:
    st.cache_data.clear()
    db_file = tmp_path / "perf50k.db"
    engine = create_engine(f"sqlite:///{db_file}")
    _create_sqlite_schema(engine)

    now = datetime.now(timezone.utc)
    n_rows = 50000
    offsets = np.arange(n_rows)
    base_ts = now - timedelta(minutes=90)
    timestamps = [(base_ts + timedelta(milliseconds=int(o * 100))).strftime("%Y-%m-%d %H:%M:%S") for o in offsets]
    df_preds = pd.DataFrame(
        {
            "request_id": [f"r-{i}" for i in range(n_rows)],
            "created_at": timestamps,
            "default_probability": np.where(offsets % 4 == 0, 0.71, 0.15),
            "prediction": (offsets % 4 == 0).astype(int),
            "model_name": "loan-default-xgb",
            "model_alias": "champion",
            "model_version": np.where(offsets < 35000, "3", "9"),
            "latency_ms": 11.0 + (offsets % 9),
        }
    )
    df_preds.to_sql("predictions", engine, if_exists="append", index=False, chunksize=5000)

    try:
        st.cache_data.clear()
        t0 = time.perf_counter()
        totals = query_traffic_totals(engine, hours=2)
        traffic = query_traffic_per_minute(engine, hours=2)
        latency = query_latency_per_minute(engine, hours=2)
        pred_rate = query_predicted_default_rate(engine, block_size=500, max_rows=50000)
        elapsed = time.perf_counter() - t0

        assert int(totals.iloc[0]["total_requests"]) == n_rows
        assert int(traffic["n"].sum()) == n_rows
        assert not latency.empty
        assert len(pred_rate) == 100
        assert elapsed < 2.0, f"50k-row dashboard queries took {elapsed:.2f}s (expected < 2.0s)"
    finally:
        engine.dispose()


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run against live Docker dashboard + read-only Postgres",
)
def test_live_dashboard_readonly_db_and_http() -> None:
    ro_user = os.getenv("DASHBOARD_DB_USER", "dashboard_ro")
    ro_pass = os.getenv("DASHBOARD_DB_PASSWORD", "dashboard_ro_local_secret")
    ro_url = f"postgresql+psycopg2://{ro_user}:{ro_pass}@127.0.0.1:5432/drift_watchdog"
    engine = create_engine(ro_url)
    try:
        with engine.connect() as conn:
            count = conn.execute(text("SELECT count(*) FROM predictions")).scalar()
            assert count is not None and count >= 0
            with pytest.raises(ProgrammingError):
                conn.execute(
                    text(
                        """
                        INSERT INTO predictions (
                            request_id, default_probability, prediction,
                            model_name, model_alias, model_version, latency_ms
                        ) VALUES ('ro-fail-test', 0.1, 0, 'm', 'champion', '3', 1.0)
                        """
                    )
                )
    finally:
        engine.dispose()

    resp = requests.get("http://127.0.0.1:8501/_stcore/health", timeout=10.0)
    assert resp.status_code == 200
    page_resp = requests.get("http://127.0.0.1:8501/", timeout=10.0)
    assert page_resp.status_code == 200

