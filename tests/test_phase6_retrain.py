"""Offline unit tests and live integration tests for Phase 6 alerting & retraining."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from monitor.alerts import format_message, next_episode_state, send_telegram, should_alert
from training.config import (
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
)
from training.retrain import (
    build_training_set,
    check_guards,
    retrain_from_db,
    train_challenger,
)
from training.train_baseline import build_preprocessor


def _make_synthetic_df(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, Any] = {
        "request_id": [f"req-{i:04d}" for i in range(n)],
        "created_at": [datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc) + timedelta(seconds=i) for i in range(n)],
        "loan_amount": rng.uniform(50000, 500000, n),
        "term": rng.choice([180.0, 360.0], n),
        "property_value": rng.uniform(80000, 650000, n),
        "income": rng.uniform(2000, 15000, n),
        "Credit_Score": rng.uniform(520, 850, n),
        "LTV": rng.uniform(40, 98, n),
        "dtir1": rng.uniform(15, 55, n),
        "loan_limit": rng.choice(["cf", "ncf"], n),
        "approv_in_adv": rng.choice(["pre", "nopre"], n),
        "loan_type": rng.choice(["type1", "type2", "type3"], n),
        "loan_purpose": rng.choice(["p1", "p2", "p3", "p4"], n),
        "Credit_Worthiness": rng.choice(["l1", "l2"], n),
        "open_credit": rng.choice(["nopc", "opc"], n),
        "business_or_commercial": rng.choice(["nob/c", "b/c"], n),
        "Neg_ammortization": rng.choice(["not_neg", "neg_amm"], n),
        "interest_only": rng.choice(["not_int", "int_only"], n),
        "occupancy_type": rng.choice(["pr", "sr", "ir"], n),
        "total_units": rng.choice(["1U", "2U"], n),
        "credit_type": rng.choice(["EXP", "CRIF", "CIB"], n),
        "co-applicant_credit_type": rng.choice(["CIB", "EXP"], n),
        "submission_of_application": rng.choice(["to_inst", "not_inst"], n),
        "Region": rng.choice(["North", "south", "central"], n),
        TARGET_COLUMN: rng.choice([0, 1], n, p=[0.8, 0.2]),
    }
    df = pd.DataFrame(data)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype("float64")
    return df


def test_five_consecutive_triggers_produce_one_alert_then_clear_allows_second() -> None:
    """5 consecutive True windows emit 1 alert; False resets episode for a 2nd alert."""
    sequence = [True, True, True, True, True, False, True]
    prev_trig = False
    open_ep = False
    ep_id = 0
    fired: list[tuple[bool, int]] = []

    for now_trig in sequence:
        fire, ep_id, open_ep = next_episode_state(prev_trig, now_trig, ep_id, open_ep)
        fired.append((fire, ep_id))
        prev_trig = now_trig

    assert [f for f, _ in fired] == [True, False, False, False, False, False, True]
    assert fired[0][1] == 1
    assert fired[-1][1] == 2
    assert should_alert(False, True, False) is True
    assert should_alert(True, True, True) is False


def test_telegram_failure_and_missing_token_never_crash() -> None:
    """Missing token, HTTP 500, and network exceptions return (False, error_text)."""
    msg = format_message(
        rule_name="weighted_0.015_t0.10_M3",
        weighted_drift=0.0194,
        top_features=[{"feature_name": "income", "drift_score": 1.83, "stat_method": "wasserstein"}],
        window_start=datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc),
        window_end=datetime(2026, 12, 5, 12, 10, tzinfo=timezone.utc),
        report_path="/reports/latest.html",
        episode_id=1,
    )
    assert "weighted_0.015_t0.10_M3" in msg
    assert "income" in msg

    ok_missing, err_missing = send_telegram(None, None, msg)
    assert ok_missing is False
    assert err_missing == "telegram_not_configured"

    mock_resp = MagicMock(status_code=500, text="Internal Server Error")
    with patch("monitor.alerts.requests.post", return_value=mock_resp):
        ok_http, err_http = send_telegram("tok", "123", msg)
    assert ok_http is False
    assert "HTTP 500" in str(err_http)

    secret_tok = "123456:ABCdefSECRETtokenXYZ"
    with patch(
        "monitor.alerts.requests.post",
        side_effect=requests.Timeout(f"https://api.telegram.org/bot{secret_tok}/sendMessage timed out"),
    ):
        ok_exc, err_exc = send_telegram(secret_tok, "123", msg)
    assert ok_exc is False
    assert "timed out" in str(err_exc)
    assert secret_tok not in str(err_exc)
    assert "REDACTED" in str(err_exc)


def test_guards_block_insufficient_labels_and_cooldown() -> None:
    """Insufficient labelled rows and cooldown both log `retrain_skipped` without training."""
    ok_small, reason_small = check_guards(n_labelled=400, requests_since_last_retrain=None, min_labelled=1000)
    assert ok_small is False
    assert "insufficient_labelled_rows" in reason_small

    ok_cd, reason_cd = check_guards(n_labelled=1500, requests_since_last_retrain=1200, min_labelled=1000, cooldown_requests=5000)
    assert ok_cd is False
    assert "cooldown_active" in reason_cd

    ok_pass, reason_pass = check_guards(n_labelled=1500, requests_since_last_retrain=6000, min_labelled=1000, cooldown_requests=5000)
    assert ok_pass is True and reason_pass == "ok"

    # End-to-end mocked retrain_from_db verifies retrain_skipped logged & train_challenger NOT called
    events: list[dict[str, Any]] = []
    mock_mv = MagicMock(version="3")
    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.return_value = mock_mv

    with (
        patch("training.retrain._get_mlflow_client", return_value=mock_client),
        patch("training.retrain.fetch_recent_labelled_predictions", return_value=_make_synthetic_df(2500)),
        patch("training.retrain.count_requests_since_last_retrain", return_value=500),
        patch("training.retrain.log_model_event", side_effect=lambda **kw: events.append(kw) or 1),
        patch("training.retrain.train_challenger") as mock_train,
    ):
        res_cd = retrain_from_db(engine=MagicMock(), alert_id=7, tracking_uri="sqlite:///unused.db")
        assert res_cd["status"] == "retrain_skipped"
        assert "cooldown_active" in res_cd["reason"]
        mock_train.assert_not_called()
        assert events[-1]["event_type"] == "retrain_skipped"
        assert events[-1]["alert_id"] == 7

    with (
        patch("training.retrain._get_mlflow_client", return_value=mock_client),
        patch("training.retrain.fetch_recent_labelled_predictions", return_value=_make_synthetic_df(200)),
        patch("training.retrain.count_requests_since_last_retrain", return_value=None),
        patch("training.retrain.log_model_event", side_effect=lambda **kw: events.append(kw) or 2),
        patch("training.retrain.train_challenger") as mock_train,
    ):
        res_small = retrain_from_db(engine=MagicMock(), alert_id=8, tracking_uri="sqlite:///unused.db")
        assert res_small["status"] == "retrain_skipped"
        assert "insufficient_labelled_rows" in res_small["reason"]
        mock_train.assert_not_called()
        assert events[-1]["event_type"] == "retrain_skipped"


def test_build_training_set_reserves_newest_holdout_by_time() -> None:
    """Newest 30% of recent rows are strictly held out and ordered by created_at."""
    recent_df = _make_synthetic_df(100, seed=1)
    old_df = _make_synthetic_df(200, seed=2)

    train_comb, holdout_df, holdout_ids = build_training_set(
        recent_df=recent_df,
        old_train_df=old_df,
        holdout_frac=0.3,
        old_sample_size=50,
    )
    assert len(holdout_df) == 30
    assert holdout_ids == [f"req-{i:04d}" for i in range(70, 100)]
    # 70 recent train rows + 50 old sampled rows = 120 rows
    assert len(train_comb) == 120

    # Repeated replay LoanIDs cannot leak across train and holdout
    dup_df = _make_synthetic_df(40, seed=3)
    # Assign 20 unique loans repeated twice (early pass + late pass)
    dup_df["request_id"] = [f"p1-loan-{1000 + (i % 20)}-idx-{i % 20}" for i in range(40)]
    comb_dup, hold_dup, hold_dup_ids = build_training_set(
        recent_df=dup_df,
        old_train_df=old_df,
        holdout_frac=0.3,
        old_sample_size=0,
    )
    from simulator.release_labels import extract_loan_id

    hold_loans = {extract_loan_id(rid) for rid in hold_dup_ids}
    # All repeated rows for holdout loans are excluded from recent_train (6 holdout loans => 28 train rows, 6 holdout)
    assert len(hold_loans) == 6
    assert len(hold_dup) == 6
    assert len(comb_dup) == 40 - 12


def test_train_challenger_registers_challenger_and_preserves_champion(tmp_path: Path) -> None:
    """Offline MLflow test: challenger gets @challenger + holdout artifact; @champion untouched."""
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    db_uri = f"sqlite:///{(tmp_path / 'mlflow_phase6.db').as_posix()}"
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment("phase6-unit-baseline")
    client = MlflowClient(tracking_uri=db_uri)

    old_df = _make_synthetic_df(200, seed=10)
    recent_df = _make_synthetic_df(120, seed=20)

    champ_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, random_state=42)),
        ]
    )
    X_init = old_df[FEATURE_COLUMNS]
    y_init = old_df[TARGET_COLUMN]
    champ_pipe.fit(X_init, y_init)

    with mlflow.start_run(run_name="init_champ"):
        mlflow.log_params({"model_family": "logistic_regression", "max_iter": 500, "C": 0.5})
        sig = infer_signature(X_init.head(3), champ_pipe.predict_proba(X_init.head(3)))
        info = mlflow.sklearn.log_model(
            sk_model=champ_pipe,
            name="model",
            signature=sig,
            input_example=X_init.head(3),
            serialization_format="cloudpickle",
            pip_requirements=["scikit-learn"],
            registered_model_name=REGISTERED_MODEL_NAME,
        )
    champ_ver = str(info.registered_model_version)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS, champ_ver)

    res = train_challenger(
        recent_df=recent_df,
        old_train_df=old_df,
        tracking_uri=db_uri,
        holdout_frac=0.3,
        old_sample_size=100,
    )
    assert res["status"] == "challenger_registered"
    assert res["champion_version"] == champ_ver
    assert res["challenger_version"] != champ_ver

    # Verify @champion is unchanged and @challenger points to the new version
    assert str(client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version) == champ_ver
    assert str(client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "challenger").version) == res["challenger_version"]

    # Verify holdout_request_ids.json artifact was logged
    local_art = mlflow.artifacts.download_artifacts(
        run_id=res["challenger_run_id"],
        artifact_path="holdout/holdout_request_ids.json",
    )
    saved_ids = json.loads(Path(local_art).read_text(encoding="utf-8"))
    assert len(saved_ids) == res["holdout_count"] == 36


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run against live Docker MLflow + Postgres",
)
def test_live_phase6_tables_and_registry() -> None:
    """Verify alerts & model_events exist and @champion/@challenger aliases in live MLflow."""
    from mlflow import MlflowClient
    from sqlalchemy import create_engine, text

    from db.logger import build_database_url
    from training.bootstrap import find_baseline_version

    db_url = build_database_url() or "postgresql+psycopg2://watchdog:watchdog_local_secret@127.0.0.1:5432/drift_watchdog"
    engine = create_engine(db_url)
    try:
        with engine.connect() as conn:
            tables = {
                r[0]
                for r in conn.execute(
                    text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
                )
            }
            assert {"predictions", "labels", "drift_runs", "feature_drift_scores", "alerts", "model_events"} <= tables
    finally:
        engine.dispose()

    client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
    champ = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    baseline_ver = find_baseline_version(client, REGISTERED_MODEL_NAME)
    assert baseline_ver is not None
    assert int(champ.version) >= int(baseline_ver)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

