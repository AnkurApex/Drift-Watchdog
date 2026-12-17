"""Offline and live integration tests for Phase 7 promotion gate and rollback."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monitor.drift_job import (
    _fetch_active_champion_perf_baselines,
    load_version_monitoring_artifacts,
    maybe_auto_rollback_promoted,
)
from training.config import (
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
)
from training.promote import evaluate_and_promote, evaluate_promotion_gate
from training.rollback import rollback_champion
from training.train_baseline import build_preprocessor, extract_raw_feature_importances


def _make_holdout_arrays(
    n: int = 400,
    champ_acc_flip: float = 0.28,
    chal_acc_flip: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.choice([0, 1], size=n, p=[0.75, 0.25])
    champ_probs = np.where(y == 1, 0.78, 0.20).astype(np.float64)
    chal_probs = np.where(y == 1, 0.85, 0.15).astype(np.float64)

    champ_flip = rng.random(n) < champ_acc_flip
    chal_flip = rng.random(n) < chal_acc_flip
    champ_probs = np.where(champ_flip, 1.0 - champ_probs, champ_probs)
    chal_probs = np.where(chal_flip, 1.0 - chal_probs, chal_probs)
    return y, champ_probs, chal_probs


def test_gate_rejects_noisy_challenger_and_promotes_clear_winner() -> None:
    """Challenger within noise is rejected; clearly stronger challenger is promoted."""
    # 1. Within noise: tiny +0.004 F1 gain on 600 rows whose paired bootstrap CI crosses zero
    rng = np.random.default_rng(7)
    y_noise = rng.choice([0, 1], size=600, p=[0.75, 0.25])
    champ_p = np.where(y_noise == 1, 0.65, 0.30)
    chal_p = champ_p.copy()
    pos_idx = np.where(y_noise == 1)[0]
    neg_idx = np.where(y_noise == 0)[0]
    champ_p[pos_idx[:6]] = 0.40
    chal_p[pos_idx[:3]] = 0.40
    chal_p[neg_idx[:3]] = 0.60

    noisy = evaluate_promotion_gate(
        y_true=y_noise,
        champion_probs=champ_p,
        challenger_probs=chal_p,
        champion_latency_ms=10.0,
        challenger_latency_ms=10.2,
        bootstrap_seed=42,
    )
    assert noisy["approved"] is False
    assert noisy["checks"]["bootstrap_ci_ok"] is False or noisy["checks"]["f1_margin_ok"] is False

    # 2. Clear winner: strong F1 and AUC improvement
    y_clear, cp_clear, chp_clear = _make_holdout_arrays(n=600, champ_acc_flip=0.30, chal_acc_flip=0.04)
    winner = evaluate_promotion_gate(
        y_true=y_clear,
        champion_probs=cp_clear,
        challenger_probs=chp_clear,
        champion_latency_ms=10.0,
        challenger_latency_ms=11.0,
        bootstrap_seed=42,
    )
    assert winner["approved"] is True
    assert winner["f1_diff"] >= 0.02
    assert winner["f1_diff_ci_low"] > 0.0
    assert winner["auc_diff"] >= -0.01
    assert winner["latency_increase_frac"] <= 0.25


def test_gate_blocks_auc_regression_and_latency_regression() -> None:
    """AUC drop > 0.01 blocks promotion; latency blocks only when > +25% AND > +5 ms."""
    rng = np.random.default_rng(99)
    y = np.array([1] * 150 + [0] * 450)
    champ_p = np.concatenate([
        rng.uniform(0.46, 0.49, size=90),
        rng.uniform(0.55, 0.90, size=60),
        rng.uniform(0.05, 0.40, size=450),
    ])
    chal_p = np.concatenate([
        rng.uniform(0.51, 0.52, size=128),
        rng.uniform(0.10, 0.20, size=22),
        rng.uniform(0.35, 0.49, size=435),
        rng.uniform(0.55, 0.60, size=15),
    ])
    auc_block = evaluate_promotion_gate(
        y_true=y,
        champion_probs=champ_p,
        challenger_probs=chal_p,
        champion_latency_ms=10.0,
        challenger_latency_ms=10.5,
        bootstrap_seed=42,
    )
    assert auc_block["f1_diff"] > 0.02
    assert auc_block["auc_diff"] < -0.01
    assert auc_block["checks"]["auc_guard_ok"] is False
    assert auc_block["approved"] is False

    y_ok, cp_ok, chp_ok = _make_holdout_arrays(n=600, champ_acc_flip=0.28, chal_acc_flip=0.05)

    # +40% relative but +4.0 ms (<= 5 ms) -> NOT blocked by small-timer jitter
    jitter_ok = evaluate_promotion_gate(
        y_true=y_ok,
        champion_probs=cp_ok,
        challenger_probs=chp_ok,
        champion_latency_ms=10.0,
        challenger_latency_ms=14.0,
        bootstrap_seed=42,
    )
    assert jitter_ok["checks"]["latency_guard_ok"] is True
    assert jitter_ok["approved"] is True

    # +60% relative AND +6.0 ms (> 5 ms) -> blocked
    lat_block = evaluate_promotion_gate(
        y_true=y_ok,
        champion_probs=cp_ok,
        challenger_probs=chp_ok,
        champion_latency_ms=10.0,
        challenger_latency_ms=16.0,
        bootstrap_seed=42,
    )
    assert lat_block["checks"]["f1_margin_ok"] is True
    assert lat_block["checks"]["auc_guard_ok"] is True
    assert lat_block["checks"]["latency_guard_ok"] is False
    assert lat_block["approved"] is False

    # Verify score_models_on_holdout strictly interleaves call order
    from training.promote import score_models_on_holdout

    call_order: list[str] = []

    class _FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
            call_order.append(self.tag)
            return np.column_stack([np.full(len(X), 0.7), np.full(len(X), 0.3)])

    score_models_on_holdout(_FakeModel("champ"), _FakeModel("chal"), pd.DataFrame({"x": [1, 2, 3]}), n_repeats=4)
    # First 2 calls are warmup ("champ", "chal"); next 4 repeats interleave AB, BA, AB, BA
    assert call_order[2:] == ["champ", "chal", "chal", "champ", "champ", "chal", "chal", "champ"]


def test_gate_defers_when_holdout_below_min_rows_or_positives() -> None:
    """Below 500 holdout rows or 80 positives -> deferred_insufficient_holdout."""
    y_small, cp_s, chp_s = _make_holdout_arrays(n=450, champ_acc_flip=0.30, chal_acc_flip=0.05)
    res_rows = evaluate_promotion_gate(
        y_true=y_small,
        champion_probs=cp_s,
        challenger_probs=chp_s,
        champion_latency_ms=20.0,
        challenger_latency_ms=20.0,
    )
    assert res_rows["status"] == "deferred_insufficient_holdout"
    assert res_rows["approved"] is False
    assert res_rows["deferred"] is True

    # 600 rows but only 50 positives (< 80)
    y_few_pos = np.array([1] * 50 + [0] * 550)
    cp_fp = np.where(y_few_pos == 1, 0.30, 0.60)
    chp_fp = np.where(y_few_pos == 1, 0.90, 0.10)
    res_pos = evaluate_promotion_gate(
        y_true=y_few_pos,
        champion_probs=cp_fp,
        challenger_probs=chp_fp,
        champion_latency_ms=20.0,
        challenger_latency_ms=20.0,
    )
    assert res_pos["status"] == "deferred_insufficient_holdout"
    assert res_pos["approved"] is False
    assert res_pos["holdout_positives"] == 50


def test_holdout_leak_zero_shared_loan_ids() -> None:
    """Repeated LoanID replays have zero overlap between training and holdout."""
    from training.retrain import build_training_set

    rng = np.random.default_rng(123)
    # 50 unique LoanIDs repeated across 3 replay passes = 150 rows
    rows = []
    for p_idx in range(3):
        for loan_idx in range(50):
            loan_id = 5000 + loan_idx
            row = {col: 100.0 if col in NUMERIC_FEATURES else "x" for col in FEATURE_COLUMNS}
            row["loan_type"] = "type1"
            row["income"] = float(rng.uniform(3000, 9000))
            row[TARGET_COLUMN] = int(loan_idx % 5 == 0)
            row["request_id"] = f"pass{p_idx}-loan-{loan_id}-idx-{loan_idx}"
            row["created_at"] = pd.Timestamp("2026-12-06T00:00:00Z") + pd.to_timedelta(int(p_idx * 50 + loan_idx), unit="s")
            rows.append(row)
    recent_df = pd.DataFrame(rows)
    recent_df[NUMERIC_FEATURES] = recent_df[NUMERIC_FEATURES].astype("float64")
    old_df = recent_df.iloc[:10].copy()

    # Keep ID trace via loan_id in holdout vs recent_train by inspecting helper directly
    train_comb, holdout_df, holdout_ids = build_training_set(
        recent_df=recent_df,
        old_train_df=old_df,
        holdout_frac=0.3,
        old_sample_size=0,
    )
    # 50 unique loans * 0.3 = 15 holdout loans (last 15: 5035..5049)
    # Training has the remaining 35 loans * 3 passes = 105 rows
    from simulator.release_labels import extract_loan_id

    holdout_loans = {extract_loan_id(rid) for rid in holdout_ids}
    assert len(holdout_loans) == 15
    assert len(holdout_df) == 15
    assert len(train_comb) == 105
    # Verify none of the holdout income fingerprints (unique per row? wait: check LoanID via income!)
    # Even simpler: check directly using unique per-LoanID income markers!
    markers_df = recent_df.copy()
    for i in range(len(markers_df)):
        lid = extract_loan_id(markers_df.loc[i, "request_id"])
        markers_df.loc[i, "income"] = float(lid)
    t_m, h_m, _ = build_training_set(markers_df, old_df, holdout_frac=0.3, old_sample_size=0)
    train_loan_markers = set(t_m["income"].astype(int).tolist())
    hold_loan_markers = set(h_m["income"].astype(int).tolist())
    assert len(train_loan_markers & hold_loan_markers) == 0


def _register_test_models(tmp_path: Path, shift_income_ref: bool = True) -> tuple[str, pd.DataFrame, list[str]]:
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    db_uri = f"sqlite:///{(tmp_path / 'mlflow_p7.db').as_posix()}"
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment("phase7-unit")
    client = MlflowClient(tracking_uri=db_uri)

    rng = np.random.default_rng(11)
    n = 800
    df = pd.DataFrame(
        {
            "loan_amount": rng.uniform(80_000, 400_000, n),
            "term": rng.choice([180.0, 360.0], n),
            "property_value": rng.uniform(120_000, 600_000, n),
            "income": rng.uniform(3_000, 12_000, n),
            "Credit_Score": rng.uniform(550, 820, n),
            "LTV": rng.uniform(40, 95, n),
            "dtir1": rng.uniform(15, 50, n),
            "loan_limit": rng.choice(["cf", "ncf"], n),
            "approv_in_adv": rng.choice(["nopre", "pre"], n),
            "loan_type": rng.choice(["type1", "type2"], n),
            "loan_purpose": rng.choice(["p1", "p2"], n),
            "Credit_Worthiness": rng.choice(["l1", "l2"], n),
            "open_credit": rng.choice(["nopc", "opc"], n),
            "business_or_commercial": rng.choice(["nob/c", "b/c"], n),
            "Neg_ammortization": rng.choice(["not_neg", "neg_amm"], n),
            "interest_only": rng.choice(["not_int", "int_only"], n),
            "occupancy_type": rng.choice(["pr", "sr"], n),
            "total_units": rng.choice(["1U", "2U"], n),
            "credit_type": rng.choice(["EXP", "CRIF"], n),
            "co-applicant_credit_type": rng.choice(["CIB", "EXP"], n),
            "submission_of_application": rng.choice(["to_inst", "not_inst"], n),
            "Region": rng.choice(["North", "south"], n),
            TARGET_COLUMN: rng.choice([0, 1], n, p=[0.75, 0.25]),
        }
    )
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype("float64")
    df["request_id"] = [f"req-{i:04d}" for i in range(n)]

    def _fit_and_log(run_name: str, train_sub: pd.DataFrame, ref_income_mult: float) -> str:
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)),
            ]
        )
        X_tr = train_sub[FEATURE_COLUMNS]
        pipe.fit(X_tr, train_sub[TARGET_COLUMN])
        imps = extract_raw_feature_importances(pipe)
        ref_df = X_tr.copy()
        ref_df["income"] = ref_df["income"] * ref_income_mult
        pred_ref = pd.DataFrame({"default_probability": pipe.predict_proba(ref_df)[:, 1]})
        with mlflow.start_run(run_name=run_name):
            art_dir = tmp_path / f"{run_name}_arts"
            art_dir.mkdir(parents=True, exist_ok=True)
            hold_file = art_dir / "holdout_request_ids.json"
            hold_ids = df["request_id"].iloc[250:].tolist()
            hold_file.write_text(json.dumps(hold_ids), encoding="utf-8")
            mlflow.log_artifact(str(hold_file), artifact_path="holdout")

            imp_file = art_dir / "feature_importances.json"
            imp_file.write_text(json.dumps(imps), encoding="utf-8")
            mlflow.log_artifact(str(imp_file), artifact_path="feature_importances")

            feat_file = art_dir / "feature_reference.csv"
            ref_df.to_csv(feat_file, index=False)
            mlflow.log_artifact(str(feat_file), artifact_path="reference_data")

            pred_file = art_dir / "prediction_reference.csv"
            pred_ref.to_csv(pred_file, index=False)
            mlflow.log_artifact(str(pred_file), artifact_path="reference_data")

            sig = infer_signature(X_tr.head(3), pipe.predict_proba(X_tr.head(3)))
            info = mlflow.sklearn.log_model(
                sk_model=pipe,
                name="model",
                signature=sig,
                serialization_format="cloudpickle",
                pip_requirements=["scikit-learn"],
                registered_model_name=REGISTERED_MODEL_NAME,
            )
            return str(info.registered_model_version)

    v1 = _fit_and_log("v1_champ", df.iloc[:250], ref_income_mult=1.0)
    v2 = _fit_and_log("v2_chal", df.iloc[:250], ref_income_mult=2.5 if shift_income_ref else 1.0)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "champion", v1)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "challenger", v2)
    return db_uri, df.iloc[250:].copy(), df["request_id"].iloc[250:].tolist()


def test_failed_reload_reverts_alias_and_logs_rolled_back(tmp_path: Path) -> None:
    """If /health does not confirm new version during promotion, @champion reverts automatically."""
    from mlflow import MlflowClient

    from training.rollback import reload_and_verify_api

    with (
        patch("training.rollback.requests.post", return_value=MagicMock(status_code=200)),
        patch(
            "training.rollback.requests.get",
            return_value=MagicMock(
                status_code=200,
                json=lambda: {"status": "ok", "model_version": "1"},
            ),
        ),
    ):
        ok, detail = reload_and_verify_api(expected_version="2", api_url="http://api.test:8000")
    assert ok is False
    assert "/health mismatch" in detail

    db_uri, holdout_df, _ = _register_test_models(tmp_path)
    events: list[dict[str, Any]] = []
    y_h = holdout_df[TARGET_COLUMN].to_numpy(dtype=int)
    champ_p = np.where(y_h == 1, 0.30, 0.60)
    chal_p = np.where(y_h == 1, 0.90, 0.10)

    with (
        patch("training.promote.fetch_holdout_dataset", return_value=holdout_df),
        patch("training.promote.score_models_on_holdout", return_value=(champ_p, chal_p, 10.0, 10.5)),
        patch("training.promote.reload_and_verify_api", return_value=(False, "/health mismatch: model_version=1")),
        patch("training.promote.log_model_event", side_effect=lambda **kw: events.append(kw) or 1),
    ):
        res = evaluate_and_promote(
            engine=MagicMock(),
            tracking_uri=db_uri,
            api_url="http://api.test:8000",
        )

    assert res["status"] == "rolled_back"
    client = MlflowClient(tracking_uri=db_uri)
    assert str(client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion").version) == "1"
    assert events[-1]["event_type"] == "rolled_back"
    assert "/health mismatch" in events[-1]["reason"]


def test_promote_then_rollback_restores_version_and_reference_data(tmp_path: Path) -> None:
    """Promote moves to v2 + v2 reference; rollback restores v1 + v1 reference."""
    from mlflow import MlflowClient

    db_uri, holdout_df, _ = _register_test_models(tmp_path, shift_income_ref=True)
    events: list[dict[str, Any]] = []
    y_h = holdout_df[TARGET_COLUMN].to_numpy(dtype=int)
    champ_p = np.where(y_h == 1, 0.30, 0.60)
    chal_p = np.where(y_h == 1, 0.90, 0.10)
    reports_dir = tmp_path / "reports"

    with (
        patch("training.promote.fetch_holdout_dataset", return_value=holdout_df),
        patch("training.promote.score_models_on_holdout", return_value=(champ_p, chal_p, 10.0, 10.2)),
        patch("training.promote.reload_and_verify_api", return_value=(True, "ok")),
        patch("training.promote.log_model_event", side_effect=lambda **kw: events.append(kw) or len(events)),
    ):
        promo = evaluate_and_promote(engine=MagicMock(), tracking_uri=db_uri)

    assert promo["status"] == "promoted"
    assert promo["new_champion_version"] == "2"
    assert events[-1]["event_type"] == "promoted"

    client = MlflowClient(tracking_uri=db_uri)
    mv2 = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert str(mv2.version) == "2"
    ref_v2, _, _ = load_version_monitoring_artifacts(
        model_version="2", run_id=mv2.run_id, tracking_uri=db_uri, reports_dir=reports_dir
    )

    with (
        patch("training.rollback.reload_and_verify_api", return_value=(True, "ok")),
        patch("training.rollback.log_model_event", side_effect=lambda **kw: events.append(kw) or len(events)),
    ):
        rb = rollback_champion(engine=MagicMock(), tracking_uri=db_uri, reason="test_restore")

    assert rb["status"] == "rolled_back"
    assert rb["from_version"] == "2"
    assert rb["to_version"] == "1"
    assert events[-1]["event_type"] == "rolled_back"

    mv1 = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion")
    assert str(mv1.version) == "1"
    ref_v1, _, _ = load_version_monitoring_artifacts(
        model_version="1", run_id=mv1.run_id, tracking_uri=db_uri, reports_dir=reports_dir
    )
    # v2 carried the 2.5x shifted reference; rollback to v1 restores unshifted reference
    assert float(ref_v2["income"].mean()) == pytest.approx(2.5 * float(ref_v1["income"].mean()), rel=1e-4)

    # Dry-run on evaluate_and_promote does not modify alias or log events
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "challenger", "2")
    events_before = len(events)
    with (
        patch("training.promote.fetch_holdout_dataset", return_value=holdout_df),
        patch("training.promote.score_models_on_holdout", return_value=(champ_p, chal_p, 10.0, 10.2)),
        patch("training.promote.log_model_event", side_effect=lambda **kw: events.append(kw) or len(events)),
    ):
        dry = evaluate_and_promote(engine=MagicMock(), tracking_uri=db_uri, dry_run=True)
    assert dry["status"] == "dry_run_promoted"
    assert len(events) == events_before
    assert str(client.get_model_version_by_alias(REGISTERED_MODEL_NAME, "champion").version) == "1"


def test_auto_rollback_triggers_when_post_promo_f1_drops_below_2sigma(tmp_path: Path) -> None:
    """Automatic rollback fires if post-promotion rolling F1 < holdout_f1 - 2*sigma."""
    from datetime import datetime, timezone

    mock_conn = MagicMock()
    mock_conn.execute.return_value.mappings.return_value.first.return_value = {
        "event_type": "promoted",
        "champion_version": "4",
        "created_at": datetime.now(timezone.utc),
        "metrics": {"holdout_f1": 0.50},
    }
    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.return_value = mock_conn

    with (
        patch(
            "monitor.drift_job.compute_rolling_performance",
            return_value={"rolling_labelled_count": 2000, "rolling_auc": 0.72, "rolling_f1": 0.40, "perf_degraded": True},
        ),
        patch(
            "monitor.drift_job.rollback_champion",
            return_value={"status": "rolled_back", "from_version": "4", "to_version": "3"},
        ) as mock_rb,
        patch("monitor.drift_job.send_telegram", return_value=(False, "telegram_not_configured")),
    ):
        rb = maybe_auto_rollback_promoted(
            engine=mock_engine,
            active_version="4",
            tracking_uri="sqlite:///unused.db",
            min_labels=2000,
        )
    assert rb is not None
    assert rb["to_version"] == "3"
    mock_rb.assert_called_once()

    # Promoted champion rolling perf guard compares against its own holdout AUC/F1
    mock_promo_conn = MagicMock()
    mock_promo_conn.execute.return_value.mappings.return_value.first.return_value = {
        "event_type": "promoted",
        "champion_version": "12",
        "metrics": {"holdout_roc_auc": 0.6962, "holdout_f1": 0.3620},
    }
    mock_promo_engine = MagicMock()
    mock_promo_engine.connect.return_value.__enter__.return_value = mock_promo_conn
    b_auc, b_f1 = _fetch_active_champion_perf_baselines(mock_promo_engine, "12")
    assert b_auc == pytest.approx(0.6962)
    assert b_f1 == pytest.approx(0.3620)


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run against live Docker MLflow + API + Postgres",
)
def test_live_promote_health_and_rollback_cycle() -> None:
    """Integration: verify live /health + model_events + rollback consistency."""
    from mlflow import MlflowClient
    from sqlalchemy import create_engine, text

    from db.logger import build_database_url

    client = MlflowClient(tracking_uri="http://127.0.0.1:5000")
    champ = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    health_resp = requests.get("http://127.0.0.1:8000/health", timeout=10.0)
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert str(body["model_version"]) == str(champ.version)

    db_url = build_database_url() or "postgresql+psycopg2://watchdog:watchdog_local_secret@127.0.0.1:5432/drift_watchdog"
    engine = create_engine(db_url)
    try:
        with engine.connect() as conn:
            event_types = set(
                conn.execute(text("SELECT DISTINCT event_type FROM model_events")).scalars().all()
            )
            allowed = {
                "retrain_started",
                "retrain_skipped",
                "challenger_registered",
                "deferred_insufficient_holdout",
                "rejected",
                "promoted",
                "rolled_back",
                "needs_human_review",
            }
            assert event_types <= allowed
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
