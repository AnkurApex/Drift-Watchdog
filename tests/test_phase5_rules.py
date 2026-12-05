"""Unit tests for Phase 5 pure drift decision rules, DB restart persistence, and scorer parity."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from monitor.drift_job import compute_drift_report, fetch_prior_window_hits
from monitor.rules import RuleParams, check_consecutive, evaluate_window
from monitor.threshold_study import build_reference_stats, score_window_fast
from training.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def test_rule_respects_k_minimum_features() -> None:
    """No single-window hit when drifted count is below K."""
    importances = {"income": 0.02, "LTV": 0.02, "Credit_Score": 0.006}
    scores = {"income": 0.5, "LTV": 0.03, "Credit_Score": 0.02}

    params_k2 = RuleParams(name="k2", feature_threshold=0.1, min_drifted_features=2)
    res = evaluate_window(scores, importances, params_k2)
    assert res.drifted_count == 1
    assert res.drifted_features == ["income"]
    assert res.window_passed_single is False

    scores_two = {"income": 0.5, "LTV": 0.15, "Credit_Score": 0.02}
    res2 = evaluate_window(scores_two, importances, params_k2)
    assert res2.drifted_count == 2
    assert res2.window_passed_single is True


def test_importance_weighted_rule_ignores_low_importance_feature() -> None:
    """Credit_Score alone fails weighted cutoff while income passes."""
    importances = {"income": 0.0194, "Credit_Score": 0.0066, "dtir1": 0.0343}
    params = RuleParams(
        name="weighted",
        feature_threshold=0.1,
        min_drifted_features=1,
        min_weighted_drift=0.015,
    )

    cs_only = evaluate_window({"income": 0.05, "Credit_Score": 1.2, "dtir1": 0.04}, importances, params)
    assert cs_only.drifted_features == ["Credit_Score"]
    assert cs_only.weighted_drift == pytest.approx(0.0066)
    assert cs_only.window_passed_single is False

    income_only = evaluate_window({"income": 1.8, "Credit_Score": 0.04, "dtir1": 0.04}, importances, params)
    assert income_only.drifted_features == ["income"]
    assert income_only.weighted_drift == pytest.approx(0.0194)
    assert income_only.window_passed_single is True


def test_check_consecutive_requires_m_and_resets_on_clean_window() -> None:
    """No alert until M consecutive hits; a clean window resets streak to 0."""
    assert check_consecutive([True], m=3) == (1, False)
    assert check_consecutive([True, True], m=3) == (2, False)
    assert check_consecutive([True, True, True], m=3) == (3, True)
    assert check_consecutive([True, True, False], m=3) == (0, False)
    assert check_consecutive([True, True, False, True, True], m=3) == (2, False)
    assert check_consecutive([True, True, False, True, True, True], m=3) == (3, True)


def test_prediction_only_rule() -> None:
    """Prediction-only rule ignores feature drift and triggers only on prediction score."""
    importances = {"income": 0.02}
    params = RuleParams(
        name="pred_only",
        feature_threshold=0.1,
        prediction_drift_threshold=0.1,
        require_feature_condition=False,
    )
    res_low = evaluate_window({"income": 2.0}, importances, params, prediction_score=0.04)
    assert res_low.window_passed_single is False

    res_high = evaluate_window({"income": 0.02}, importances, params, prediction_score=0.15)
    assert res_high.window_passed_single is True


def test_consecutive_state_persists_across_restart_via_db(tmp_path: Path) -> None:
    """Restarting monitor reads prior single_window_triggered flags from DB without losing state."""
    db_file = tmp_path / "restart_state.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    engine1 = create_engine(db_url)
    with engine1.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE drift_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    window_end TIMESTAMP NOT NULL,
                    single_window_triggered BOOLEAN NOT NULL
                )
                """
            )
        )
        t0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
        conn.execute(
            text("INSERT INTO drift_runs (window_end, single_window_triggered) VALUES (:we, :hit)"),
            [
                {"we": t0, "hit": True},
                {"we": t0 + timedelta(minutes=1), "hit": True},
            ],
        )
    engine1.dispose()

    # Simulate fresh process after restart with new SQLAlchemy engine
    engine2 = create_engine(db_url)
    try:
        prior = fetch_prior_window_hits(engine2, limit=2)
        assert prior == [True, True]
        streak, triggered = check_consecutive(prior + [True], m=3)
        assert (streak, triggered) == (3, True)

        # Clean window resets streak to 0
        streak_clean, triggered_clean = check_consecutive(prior + [False], m=3)
        assert (streak_clean, triggered_clean) == (0, False)
    finally:
        engine2.dispose()


def test_fast_study_scorer_matches_evidently_report() -> None:
    """Offline threshold_study scorer matches Evidently Report(DataDriftPreset) exactly."""
    rng = np.random.default_rng(7)
    n = 300
    ref_data = {col: rng.normal(100.0, 15.0, n) for col in NUMERIC_FEATURES}
    for col in CATEGORICAL_FEATURES:
        ref_data[col] = rng.choice(["c1", "c2", "c3"], n, p=[0.6, 0.3, 0.1])
    ref_df = pd.DataFrame(ref_data)

    cur_data = {col: rng.normal(100.0, 15.0, n) for col in NUMERIC_FEATURES}
    cur_data["income"] = rng.normal(250.0, 15.0, n)
    for col in CATEGORICAL_FEATURES:
        cur_data[col] = rng.choice(["c1", "c2", "c3"], n, p=[0.6, 0.3, 0.1])
    cur_df = pd.DataFrame(cur_data)

    val_preds = rng.uniform(0.1, 0.4, n)
    cur_preds = rng.uniform(0.3, 0.7, n)

    ref_stats = build_reference_stats(ref_df, val_preds)
    fast_scores, fast_pred_score = score_window_fast(cur_df, cur_preds, ref_stats)

    summary, feat_rows, _ = compute_drift_report(
        current_df=cur_df,
        reference_df=ref_df,
        pred_current_df=pd.DataFrame({"default_probability": cur_preds}),
        pred_reference_df=pd.DataFrame({"default_probability": val_preds}),
    )
    ev_scores = {r["feature_name"]: r["drift_score"] for r in feat_rows if r["feature_type"] != "prediction"}

    for col, fast_val in fast_scores.items():
        assert fast_val == pytest.approx(ev_scores[col], abs=1e-5)
    assert fast_pred_score == pytest.approx(summary["prediction_drift_score"], abs=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
