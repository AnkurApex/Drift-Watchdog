"""Offline synthetic tests and live integration tests for Phase 4 Evidently drift job."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest

from monitor.drift_job import compute_drift_report, prune_old_html_reports


def _make_synthetic_frame(
    seed: int,
    n: int = 600,
    income_mult: float = 1.0,
    cat_a_p: tuple[float, float] = (0.7, 0.3),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "income": rng.normal(5000.0, 1000.0, n) * income_mult,
            "ltv_num": rng.normal(70.0, 10.0, n),
            "cat_a": rng.choice(["a1", "a2"], size=n, p=list(cat_a_p)),
            "cat_b": rng.choice(["b1", "b2", "b3"], size=n, p=[0.5, 0.3, 0.2]),
        }
    )


def test_synthetic_no_drift_does_not_flag(tmp_path: Path) -> None:
    """Stable synthetic data from the same distribution must not flag drift."""
    ref = _make_synthetic_frame(seed=10, n=800)
    cur = _make_synthetic_frame(seed=20, n=800)

    summary, feature_rows, snapshot = compute_drift_report(
        current_df=cur,
        reference_df=ref,
        numeric_features=["income", "ltv_num"],
        categorical_features=["cat_a", "cat_b"],
    )

    assert summary["drifted_features_count"] == 0
    assert summary["drifted_features_share"] == pytest.approx(0.0)
    assert all(not r["drifted"] for r in feature_rows)
    assert {r["feature_name"]: r["stat_method"] for r in feature_rows} == {
        "income": "wasserstein",
        "ltv_num": "wasserstein",
        "cat_a": "jensenshannon",
        "cat_b": "jensenshannon",
    }

    html_out = tmp_path / "stable_report.html"
    snapshot.save_html(str(html_out))
    assert html_out.exists() and html_out.stat().st_size > 1000


def test_synthetic_shifted_data_flags_only_shifted_features() -> None:
    """Shifted numeric and categorical columns must flag while stable ones stay unflagged."""
    ref = _make_synthetic_frame(seed=10, n=800)
    cur = _make_synthetic_frame(seed=30, n=800, income_mult=2.5, cat_a_p=(0.2, 0.8))

    rng = np.random.default_rng(99)
    pred_ref = pd.DataFrame({"default_probability": rng.uniform(0.1, 0.35, 800)})
    pred_cur = pd.DataFrame({"default_probability": rng.uniform(0.45, 0.8, 800)})

    summary, feature_rows, _ = compute_drift_report(
        current_df=cur,
        reference_df=ref,
        pred_current_df=pred_cur,
        pred_reference_df=pred_ref,
        numeric_features=["income", "ltv_num"],
        categorical_features=["cat_a", "cat_b"],
    )

    by_name = {r["feature_name"]: r for r in feature_rows}
    assert by_name["income"]["drifted"] is True
    assert by_name["cat_a"]["drifted"] is True
    assert by_name["ltv_num"]["drifted"] is False
    assert by_name["cat_b"]["drifted"] is False
    assert by_name["default_probability"]["feature_type"] == "prediction"
    assert by_name["default_probability"]["drifted"] is True
    assert summary["drifted_features_count"] == 2
    assert summary["drifted_features_share"] == pytest.approx(0.5)
    assert summary["prediction_drifted"] is True


def test_prune_old_html_reports_keeps_newest_n(tmp_path: Path) -> None:
    """HTML report pruning deletes oldest timestamped files and keeps latest_drift_report.html."""
    latest = tmp_path / "latest_drift_report.html"
    latest.write_text("latest", encoding="utf-8")
    for idx in range(5):
        (tmp_path / f"drift_report_20261205T17000{idx}Z.html").write_text("r", encoding="utf-8")

    removed = prune_old_html_reports(tmp_path, max_reports=2)
    assert len(removed) == 3
    remaining = sorted(p.name for p in tmp_path.glob("*.html"))
    assert remaining == [
        "drift_report_20261205T170003Z.html",
        "drift_report_20261205T170004Z.html",
        "latest_drift_report.html",
    ]


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run against live Docker Postgres + monitor",
)
def test_live_drift_runs_and_idempotency() -> None:
    """Verify drift_runs, feature_drift_scores, and idempotent skip on rerun."""
    from sqlalchemy import create_engine, text

    from db.logger import build_database_url
    from monitor.drift_job import run_drift_check

    db_url = build_database_url() or "postgresql+psycopg2://watchdog:watchdog_local_secret@127.0.0.1:5432/drift_watchdog"
    engine = create_engine(db_url)
    try:
        with engine.connect() as conn:
            run_count_before = conn.execute(text("SELECT count(*) FROM drift_runs")).scalar_one()
            feat_count = conn.execute(text("SELECT count(*) FROM feature_drift_scores")).scalar_one()
            if run_count_before >= 1:
                assert feat_count >= 22
    finally:
        engine.dispose()

    # Immediate second check with no new traffic must skip idempotently.
    res = run_drift_check(database_url=db_url, tracking_uri="http://127.0.0.1:5000")
    assert res["status"] == "skipped"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

