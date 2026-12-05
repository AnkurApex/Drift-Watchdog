"""Scheduled Evidently 0.7.x drift monitoring job."""

from __future__ import annotations

import os

os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")

import argparse
import json
import logging
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import mlflow.sklearn
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import f1_score, roc_auc_score
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from db.logger import DB_COLUMN_TO_FEATURE, FEATURE_TO_DB_COLUMN, build_database_url
from monitor.alerts import format_message, next_episode_state, send_telegram
from monitor.rules import RuleParams, check_consecutive, evaluate_window, load_feature_importances
from training.config import (
    ARTIFACTS_DIR,
    BASELINE_AUC_MEAN,
    BASELINE_AUC_STD,
    BASELINE_F1_MEAN,
    BASELINE_F1_STD,
    CATEGORICAL_FEATURES,
    CHAMPION_ALIAS,
    DRIFT_CAT_METHOD,
    DRIFT_CONSECUTIVE_WINDOWS,
    DRIFT_FEATURE_THRESHOLD,
    DRIFT_INTERVAL_SECONDS,
    DRIFT_MAX_HTML_REPORTS,
    DRIFT_MIN_FEATURES,
    DRIFT_MIN_ROWS,
    DRIFT_MIN_WEIGHTED,
    DRIFT_NUM_METHOD,
    DRIFT_RULE_NAME,
    DRIFT_WINDOW_SIZE,
    FEATURE_COLUMNS,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PREDICTION_THRESHOLD,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    ROLLING_PERF_MIN_LABELS,
    ROLLING_PERF_WINDOW,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from training.retrain import retrain_from_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("drift_watchdog.monitor")
_RETRAIN_LOCK = Lock()

_DRIFT_DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS drift_runs (
        run_id SERIAL PRIMARY KEY,
        run_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        window_start TIMESTAMPTZ NOT NULL,
        window_end TIMESTAMPTZ NOT NULL,
        row_count INTEGER NOT NULL,
        model_version TEXT NOT NULL,
        drifted_features_count INTEGER NOT NULL,
        drifted_features_share DOUBLE PRECISION NOT NULL,
        prediction_drift_score DOUBLE PRECISION,
        prediction_drifted BOOLEAN,
        weighted_drift DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        single_window_triggered BOOLEAN NOT NULL DEFAULT FALSE,
        consecutive_count INTEGER NOT NULL DEFAULT 0,
        rule_triggered BOOLEAN NOT NULL DEFAULT FALSE,
        rule_name TEXT NOT NULL DEFAULT '',
        rolling_labelled_count INTEGER NOT NULL DEFAULT 0,
        rolling_auc DOUBLE PRECISION,
        rolling_f1 DOUBLE PRECISION,
        perf_degraded BOOLEAN NOT NULL DEFAULT FALSE,
        report_path TEXT NOT NULL
    );
    """,
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS weighted_drift DOUBLE PRECISION NOT NULL DEFAULT 0.0;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS single_window_triggered BOOLEAN NOT NULL DEFAULT FALSE;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS consecutive_count INTEGER NOT NULL DEFAULT 0;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS rule_triggered BOOLEAN NOT NULL DEFAULT FALSE;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS rule_name TEXT NOT NULL DEFAULT '';",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS rolling_labelled_count INTEGER NOT NULL DEFAULT 0;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS rolling_auc DOUBLE PRECISION;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS rolling_f1 DOUBLE PRECISION;",
    "ALTER TABLE drift_runs ADD COLUMN IF NOT EXISTS perf_degraded BOOLEAN NOT NULL DEFAULT FALSE;",
    """
    CREATE INDEX IF NOT EXISTS idx_drift_runs_window_end
        ON drift_runs (window_end DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS feature_drift_scores (
        id SERIAL PRIMARY KEY,
        run_id INTEGER NOT NULL REFERENCES drift_runs(run_id) ON DELETE CASCADE,
        feature_name TEXT NOT NULL,
        feature_type TEXT NOT NULL,
        stat_method TEXT NOT NULL,
        threshold DOUBLE PRECISION NOT NULL,
        drift_score DOUBLE PRECISION NOT NULL,
        drifted BOOLEAN NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_feature_drift_scores_run_id
        ON feature_drift_scores (run_id);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_feature_drift_scores_feature_name
        ON feature_drift_scores (feature_name, run_id DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS alerts (
        alert_id SERIAL PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        run_id INTEGER REFERENCES drift_runs(run_id) ON DELETE SET NULL,
        episode_id INTEGER NOT NULL,
        rule_name TEXT NOT NULL,
        weighted_drift DOUBLE PRECISION,
        top_features JSONB,
        window_start TIMESTAMPTZ,
        window_end TIMESTAMPTZ,
        report_path TEXT,
        sent BOOLEAN NOT NULL DEFAULT FALSE,
        send_error TEXT
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_alerts_episode_id
        ON alerts (episode_id DESC);
    """,
    """
    CREATE TABLE IF NOT EXISTS model_events (
        event_id SERIAL PRIMARY KEY,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        event_type TEXT NOT NULL,
        reason TEXT,
        champion_version TEXT,
        challenger_version TEXT,
        metrics JSONB,
        alert_id INTEGER REFERENCES alerts(alert_id) ON DELETE SET NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_model_events_created_at
        ON model_events (created_at DESC);
    """,
]


def ensure_drift_tables(engine: Engine) -> None:
    """Create drift_runs and feature_drift_scores idempotently."""
    with engine.begin() as conn:
        for stmt in _DRIFT_DDL_STATEMENTS:
            conn.execute(text(stmt))


def fetch_unprocessed_window(
    engine: Engine,
    window_size: int = DRIFT_WINDOW_SIZE,
    min_rows: int = DRIFT_MIN_ROWS,
) -> Optional[tuple[pd.DataFrame, datetime, datetime, str]]:
    """Load up to `window_size` new prediction rows since the last drift run."""
    with engine.connect() as conn:
        last_window_end = conn.execute(text("SELECT MAX(window_end) FROM drift_runs")).scalar_one()

        db_feature_cols = [FEATURE_TO_DB_COLUMN[col] for col in FEATURE_COLUMNS]
        select_cols = ["request_id", "created_at", *db_feature_cols, "default_probability", "model_version"]
        where_clause = "WHERE created_at > :last_window_end" if last_window_end is not None else ""
        sql = text(
            f"""
            SELECT {", ".join(select_cols)}
            FROM predictions
            {where_clause}
            ORDER BY created_at DESC
            LIMIT :window_size
            """
        )
        params: dict[str, Any] = {"window_size": window_size}
        if last_window_end is not None:
            params["last_window_end"] = last_window_end

        rows = conn.execute(sql, params).mappings().all()

    if len(rows) < min_rows:
        logger.info(
            "Skipping drift check: %d unprocessed rows (< min_rows=%d, last_window_end=%s).",
            len(rows),
            min_rows,
            last_window_end,
        )
        return None

    df = pd.DataFrame([dict(r) for r in rows])
    df = df.sort_values("created_at", ascending=True).reset_index(drop=True)
    window_start = pd.Timestamp(df["created_at"].iloc[0]).to_pydatetime()
    window_end = pd.Timestamp(df["created_at"].iloc[-1]).to_pydatetime()
    dominant_version = str(df["model_version"].mode().iloc[0])

    df = df.rename(columns=DB_COLUMN_TO_FEATURE)
    for col in NUMERIC_FEATURES + ["default_probability"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].where(df[col].notna(), None)

    return df, window_start, window_end, dominant_version


def load_feature_reference(train_path: Path = TRAIN_SPLIT_PATH) -> pd.DataFrame:
    """Load the training reference DataFrame for the 22 input features."""
    if not train_path.exists():
        raise FileNotFoundError(f"Training reference split not found at {train_path}")
    df = pd.read_csv(train_path, usecols=FEATURE_COLUMNS)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype("float64")
    return df


def load_validation_prediction_reference(
    model_version: str,
    val_path: Path = VAL_SPLIT_PATH,
    tracking_uri: Optional[str] = None,
    cache_dir: Path = REPORTS_DIR / "cache",
) -> pd.DataFrame:
    """Return validation-set predicted probabilities for `model_version` (cached)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"val_ref_predictions_v{model_version}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)

    if not val_path.exists():
        raise FileNotFoundError(f"Validation split not found at {val_path}")

    val_df = pd.read_csv(val_path, usecols=FEATURE_COLUMNS)
    val_df[NUMERIC_FEATURES] = val_df[NUMERIC_FEATURES].astype("float64")

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{model_version}"
    try:
        model = mlflow.sklearn.load_model(model_uri)
    except Exception:
        model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")

    probs = model.predict_proba(val_df)[:, 1]
    ref_preds = pd.DataFrame({"default_probability": probs.astype("float64")})
    ref_preds.to_csv(cache_file, index=False)
    logger.info("Cached validation prediction reference for v%s at %s", model_version, cache_file)
    return ref_preds


def _parse_evidently_snapshot(
    snapshot_dict: dict[str, Any],
    numeric_cols: set[str],
    feature_type_override: Optional[str] = None,
) -> tuple[int, float, list[dict[str, Any]]]:
    """Extract DriftedColumnsCount and per-column ValueDrift rows from Evidently 0.7.x dict."""
    drifted_count = 0
    drifted_share = 0.0
    test_status_by_col: dict[str, bool] = {}

    for test_entry in snapshot_dict.get("tests", []):
        name = str(test_entry.get("name", ""))
        prefix = "Value Drift for column "
        if name.startswith(prefix):
            col_name = name[len(prefix) :]
            test_status_by_col[col_name] = test_entry.get("status") == "FAIL"

    feature_rows: list[dict[str, Any]] = []
    for metric in snapshot_dict.get("metrics", []):
        cfg = metric.get("config", {})
        mtype = str(cfg.get("type", ""))
        if mtype.endswith("DriftedColumnsCount"):
            val = metric.get("value", {})
            drifted_count = int(round(float(val.get("count", 0.0))))
            drifted_share = float(val.get("share", 0.0))
        elif mtype.endswith("ValueDrift"):
            col_name = str(cfg["column"])
            score = float(metric["value"])
            threshold = float(cfg.get("threshold", 0.1))
            method = str(cfg.get("method", ""))
            ftype = feature_type_override or ("numeric" if col_name in numeric_cols else "categorical")
            drifted = test_status_by_col.get(col_name, score >= threshold)
            feature_rows.append(
                {
                    "feature_name": col_name,
                    "feature_type": ftype,
                    "stat_method": method,
                    "threshold": threshold,
                    "drift_score": round(score, 6),
                    "drifted": bool(drifted),
                }
            )

    return drifted_count, drifted_share, feature_rows


def compute_drift_report(
    current_df: pd.DataFrame,
    reference_df: pd.DataFrame,
    pred_current_df: Optional[pd.DataFrame] = None,
    pred_reference_df: Optional[pd.DataFrame] = None,
    num_method: str = DRIFT_NUM_METHOD,
    cat_method: str = DRIFT_CAT_METHOD,
    numeric_features: list[str] = NUMERIC_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    """Run Evidently 0.7.23 DataDriftPreset on features and optional prediction column."""
    feature_cols = numeric_features + categorical_features
    defn = DataDefinition(
        numerical_columns=numeric_features,
        categorical_columns=categorical_features,
    )
    ref_ds = Dataset.from_pandas(reference_df[feature_cols], data_definition=defn)
    cur_ds = Dataset.from_pandas(current_df[feature_cols], data_definition=defn)

    report = Report(
        [DataDriftPreset(num_method=num_method, cat_method=cat_method)],
        include_tests=True,
    )
    feature_snapshot = report.run(current_data=cur_ds, reference_data=ref_ds)
    drifted_count, drifted_share, feature_rows = _parse_evidently_snapshot(
        feature_snapshot.dict(),
        numeric_cols=set(numeric_features),
    )

    pred_drift_score: Optional[float] = None
    pred_drifted: Optional[bool] = None
    if pred_current_df is not None and pred_reference_df is not None:
        pred_defn = DataDefinition(numerical_columns=["default_probability"])
        pred_ref_ds = Dataset.from_pandas(pred_reference_df[["default_probability"]], data_definition=pred_defn)
        pred_cur_ds = Dataset.from_pandas(pred_current_df[["default_probability"]], data_definition=pred_defn)
        pred_snap = Report(
            [DataDriftPreset(num_method=num_method)],
            include_tests=True,
        ).run(current_data=pred_cur_ds, reference_data=pred_ref_ds)
        _, _, pred_rows = _parse_evidently_snapshot(
            pred_snap.dict(),
            numeric_cols={"default_probability"},
            feature_type_override="prediction",
        )
        if pred_rows:
            pred_drift_score = pred_rows[0]["drift_score"]
            pred_drifted = pred_rows[0]["drifted"]
            feature_rows.extend(pred_rows)

    summary = {
        "drifted_features_count": drifted_count,
        "drifted_features_share": round(drifted_share, 6),
        "prediction_drift_score": pred_drift_score,
        "prediction_drifted": pred_drifted,
    }
    return summary, feature_rows, feature_snapshot


def fetch_prior_window_hits(engine: Engine, limit: int) -> list[bool]:
    """Read the last `limit` single-window flags in chronological order from drift_runs."""
    if limit <= 0:
        return []
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT single_window_triggered
                FROM drift_runs
                ORDER BY window_end DESC
                LIMIT :limit
                """
            ),
            {"limit": limit},
        ).scalars().all()
    return [bool(flag) for flag in reversed(rows)]


def fetch_episode_state(engine: Engine) -> tuple[bool, int, bool]:
    """Read previous rule_triggered state and latest alert episode_id from Postgres."""
    with engine.connect() as conn:
        last_triggered = conn.execute(
            text("SELECT rule_triggered FROM drift_runs ORDER BY window_end DESC LIMIT 1")
        ).scalar_one_or_none()
        max_ep = conn.execute(text("SELECT COALESCE(MAX(episode_id), 0) FROM alerts")).scalar_one()
    prev_trig = bool(last_triggered) if last_triggered is not None else False
    return prev_trig, int(max_ep), prev_trig


def compute_rolling_performance(
    engine: Engine,
    window: int = ROLLING_PERF_WINDOW,
    min_labels: int = ROLLING_PERF_MIN_LABELS,
) -> dict[str, Any]:
    """Compute rolling AUC and F1 over the latest `window` labelled predictions."""
    sql = text(
        """
        SELECT p.default_probability, l.true_label
        FROM predictions p
        INNER JOIN labels l ON l.request_id = p.request_id
        ORDER BY p.created_at DESC
        LIMIT :window
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, {"window": window}).mappings().all()

    n_labels = len(rows)
    if n_labels < min_labels:
        return {
            "rolling_labelled_count": n_labels,
            "rolling_auc": None,
            "rolling_f1": None,
            "perf_degraded": False,
        }

    y_true = [int(r["true_label"]) for r in rows]
    y_prob = [float(r["default_probability"]) for r in rows]
    y_pred = [1 if p >= PREDICTION_THRESHOLD else 0 for p in y_prob]

    auc_val: Optional[float] = None
    if len(set(y_true)) >= 2:
        auc_val = round(float(roc_auc_score(y_true, y_prob)), 4)
    f1_val = round(float(f1_score(y_true, y_pred, zero_division=0)), 4)

    auc_floor = BASELINE_AUC_MEAN - 2.0 * BASELINE_AUC_STD
    f1_floor = BASELINE_F1_MEAN - 2.0 * BASELINE_F1_STD
    degraded = (auc_val is not None and auc_val < auc_floor) or (f1_val < f1_floor)
    return {
        "rolling_labelled_count": n_labels,
        "rolling_auc": auc_val,
        "rolling_f1": f1_val,
        "perf_degraded": bool(degraded),
    }


def store_alert(
    engine: Engine,
    run_id: int,
    episode_id: int,
    rule_name: str,
    weighted_drift: float,
    top_features: list[dict[str, Any]],
    window_start: datetime,
    window_end: datetime,
    report_path: str,
    sent: bool,
    send_error: Optional[str],
) -> int:
    """Insert an alert record into `alerts` and return `alert_id`."""
    sql = text(
        """
        INSERT INTO alerts (
            run_id,
            episode_id,
            rule_name,
            weighted_drift,
            top_features,
            window_start,
            window_end,
            report_path,
            sent,
            send_error
        )
        VALUES (
            :run_id,
            :episode_id,
            :rule_name,
            :weighted_drift,
            CAST(:top_features AS JSONB),
            :window_start,
            :window_end,
            :report_path,
            :sent,
            :send_error
        )
        RETURNING alert_id
        """
    )
    with engine.begin() as conn:
        return int(
            conn.execute(
                sql,
                {
                    "run_id": run_id,
                    "episode_id": episode_id,
                    "rule_name": rule_name,
                    "weighted_drift": weighted_drift,
                    "top_features": json.dumps(top_features),
                    "window_start": window_start,
                    "window_end": window_end,
                    "report_path": report_path,
                    "sent": sent,
                    "send_error": send_error,
                },
            ).scalar_one()
        )


def _run_retrain_async(
    database_url: str,
    tracking_uri: Optional[str],
    train_path: Path,
    alert_id: int,
) -> None:
    """Execute retraining in a background thread so slow training never stalls monitor."""
    if not _RETRAIN_LOCK.acquire(blocking=False):
        logger.info("Skipping async retrain for alert #%d: retrain already in progress.", alert_id)
        return
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        retrain_from_db(
            engine=engine,
            tracking_uri=tracking_uri,
            train_path=train_path,
            alert_id=alert_id,
        )
    except Exception as exc:
        logger.exception("Background retrain failed for alert #%d: %s", alert_id, exc)
    finally:
        engine.dispose()
        _RETRAIN_LOCK.release()


def store_drift_results(
    engine: Engine,
    window_start: datetime,
    window_end: datetime,
    row_count: int,
    model_version: str,
    summary: dict[str, Any],
    feature_rows: list[dict[str, Any]],
    report_path: str,
) -> int:
    """Persist one drift_runs row and all feature_drift_scores rows in a transaction."""
    insert_run_sql = text(
        """
        INSERT INTO drift_runs (
            window_start,
            window_end,
            row_count,
            model_version,
            drifted_features_count,
            drifted_features_share,
            prediction_drift_score,
            prediction_drifted,
            weighted_drift,
            single_window_triggered,
            consecutive_count,
            rule_triggered,
            rule_name,
            rolling_labelled_count,
            rolling_auc,
            rolling_f1,
            perf_degraded,
            report_path
        )
        VALUES (
            :window_start,
            :window_end,
            :row_count,
            :model_version,
            :drifted_features_count,
            :drifted_features_share,
            :prediction_drift_score,
            :prediction_drifted,
            :weighted_drift,
            :single_window_triggered,
            :consecutive_count,
            :rule_triggered,
            :rule_name,
            :rolling_labelled_count,
            :rolling_auc,
            :rolling_f1,
            :perf_degraded,
            :report_path
        )
        RETURNING run_id
        """
    )
    insert_feat_sql = text(
        """
        INSERT INTO feature_drift_scores (
            run_id,
            feature_name,
            feature_type,
            stat_method,
            threshold,
            drift_score,
            drifted
        )
        VALUES (
            :run_id,
            :feature_name,
            :feature_type,
            :stat_method,
            :threshold,
            :drift_score,
            :drifted
        )
        """
    )

    with engine.begin() as conn:
        run_id = int(
            conn.execute(
                insert_run_sql,
                {
                    "window_start": window_start,
                    "window_end": window_end,
                    "row_count": row_count,
                    "model_version": model_version,
                    "drifted_features_count": summary["drifted_features_count"],
                    "drifted_features_share": summary["drifted_features_share"],
                    "prediction_drift_score": summary["prediction_drift_score"],
                    "prediction_drifted": summary["prediction_drifted"],
                    "weighted_drift": summary.get("weighted_drift", 0.0),
                    "single_window_triggered": summary.get("single_window_triggered", False),
                    "consecutive_count": summary.get("consecutive_count", 0),
                    "rule_triggered": summary.get("rule_triggered", False),
                    "rule_name": summary.get("rule_name", ""),
                    "rolling_labelled_count": summary.get("rolling_labelled_count", 0),
                    "rolling_auc": summary.get("rolling_auc"),
                    "rolling_f1": summary.get("rolling_f1"),
                    "perf_degraded": summary.get("perf_degraded", False),
                    "report_path": report_path,
                },
            ).scalar_one()
        )
        if feature_rows:
            conn.execute(
                insert_feat_sql,
                [{"run_id": run_id, **row} for row in feature_rows],
            )
    return run_id


def prune_old_html_reports(
    reports_dir: Path,
    max_reports: int = DRIFT_MAX_HTML_REPORTS,
) -> list[Path]:
    """Keep only the newest `max_reports` timestamped HTML reports to bound volume usage."""
    if max_reports <= 0:
        return []
    reports = sorted(reports_dir.glob("drift_report_*.html"), key=lambda p: p.name)
    to_remove = reports[: max(0, len(reports) - max_reports)]
    for old_path in to_remove:
        old_path.unlink(missing_ok=True)
    return to_remove


def run_drift_check(
    database_url: Optional[str] = None,
    window_size: int = DRIFT_WINDOW_SIZE,
    min_rows: int = DRIFT_MIN_ROWS,
    reports_dir: Path = REPORTS_DIR,
    train_path: Path = TRAIN_SPLIT_PATH,
    val_path: Path = VAL_SPLIT_PATH,
    tracking_uri: Optional[str] = None,
    trigger_retrain: bool = True,
    async_retrain: bool = False,
) -> dict[str, Any]:
    """Execute one idempotent drift evaluation over the next unprocessed window."""
    db_url = database_url or build_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL / POSTGRES_* environment variables are required.")
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        ensure_drift_tables(engine)
        window = fetch_unprocessed_window(engine, window_size=window_size, min_rows=min_rows)
        if window is None:
            return {"status": "skipped", "reason": "insufficient_new_rows"}

        current_df, window_start, window_end, model_version = window
        reference_df = load_feature_reference(train_path=train_path)
        pred_ref_df = load_validation_prediction_reference(
            model_version=model_version,
            val_path=val_path,
            tracking_uri=tracking_uri,
            cache_dir=reports_dir / "cache",
        )

        summary, feature_rows, feature_snapshot = compute_drift_report(
            current_df=current_df,
            reference_df=reference_df,
            pred_current_df=current_df[["default_probability"]],
            pred_reference_df=pred_ref_df,
        )

        rule_params = RuleParams(
            name=DRIFT_RULE_NAME,
            feature_threshold=DRIFT_FEATURE_THRESHOLD,
            min_drifted_features=DRIFT_MIN_FEATURES,
            consecutive_windows=DRIFT_CONSECUTIVE_WINDOWS,
            min_weighted_drift=DRIFT_MIN_WEIGHTED,
        )
        imp_path = ARTIFACTS_DIR / "feature_importances.json"
        importances = load_feature_importances(imp_path) if imp_path.exists() else {}
        scores_map = {
            r["feature_name"]: float(r["drift_score"])
            for r in feature_rows
            if r["feature_type"] != "prediction"
        }
        eval_res = evaluate_window(
            scores_map,
            importances,
            rule_params,
            prediction_score=summary["prediction_drift_score"],
        )
        prior_hits = fetch_prior_window_hits(engine, limit=max(rule_params.consecutive_windows - 1, 0))
        prev_triggered, current_episode_id, open_episode = fetch_episode_state(engine)
        consecutive_count, rule_triggered = check_consecutive(
            prior_hits + [eval_res.window_passed_single],
            rule_params.consecutive_windows,
        )
        rolling_perf = compute_rolling_performance(engine)
        summary.update(
            {
                "weighted_drift": eval_res.weighted_drift,
                "single_window_triggered": eval_res.window_passed_single,
                "consecutive_count": consecutive_count,
                "rule_triggered": rule_triggered,
                "rule_name": rule_params.name,
                **rolling_perf,
            }
        )

        reports_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report_file = reports_dir / f"drift_report_{ts}.html"
        latest_file = reports_dir / "latest_drift_report.html"
        feature_snapshot.save_html(str(report_file))
        feature_snapshot.save_html(str(latest_file))
        prune_old_html_reports(reports_dir, max_reports=DRIFT_MAX_HTML_REPORTS)

        run_id = store_drift_results(
            engine=engine,
            window_start=window_start,
            window_end=window_end,
            row_count=len(current_df),
            model_version=model_version,
            summary=summary,
            feature_rows=feature_rows,
            report_path=str(report_file),
        )

        fire_alert, episode_id, _ = next_episode_state(
            previous_triggered=prev_triggered,
            now_triggered=rule_triggered,
            current_episode_id=current_episode_id,
            open_episode=open_episode,
        )
        alert_id: Optional[int] = None
        alert_sent = False
        alert_error: Optional[str] = None
        retrain_result: Optional[dict[str, Any]] = None

        if fire_alert:
            top_feats = sorted(
                [r for r in feature_rows if r["drifted"] and r["feature_type"] != "prediction"],
                key=lambda r: float(r["drift_score"]),
                reverse=True,
            )[:5]
            msg = format_message(
                rule_name=rule_params.name,
                weighted_drift=eval_res.weighted_drift,
                top_features=top_feats,
                window_start=window_start,
                window_end=window_end,
                report_path=str(report_file),
                episode_id=episode_id,
                rolling_auc=rolling_perf["rolling_auc"],
                rolling_f1=rolling_perf["rolling_f1"],
                perf_degraded=rolling_perf["perf_degraded"],
            )
            alert_sent, alert_error = send_telegram(
                token=os.getenv("TELEGRAM_BOT_TOKEN"),
                chat_id=os.getenv("TELEGRAM_CHAT_ID"),
                text=msg,
            )
            alert_id = store_alert(
                engine=engine,
                run_id=run_id,
                episode_id=episode_id,
                rule_name=rule_params.name,
                weighted_drift=eval_res.weighted_drift,
                top_features=top_feats,
                window_start=window_start,
                window_end=window_end,
                report_path=str(report_file),
                sent=alert_sent,
                send_error=alert_error,
            )
            if trigger_retrain:
                if async_retrain:
                    Thread(
                        target=_run_retrain_async,
                        args=(db_url, tracking_uri, train_path, alert_id),
                        daemon=True,
                    ).start()
                    retrain_result = {"status": "retrain_dispatched_async", "alert_id": alert_id}
                else:
                    retrain_result = retrain_from_db(
                        engine=engine,
                        tracking_uri=tracking_uri,
                        train_path=train_path,
                        alert_id=alert_id,
                    )

        drifted_names = [r["feature_name"] for r in feature_rows if r["drifted"]]
        result = {
            "status": "completed",
            "run_id": run_id,
            "row_count": len(current_df),
            "model_version": model_version,
            "window_start": window_start.isoformat(),
            "window_end": window_end.isoformat(),
            "drifted_features_count": summary["drifted_features_count"],
            "drifted_features_share": summary["drifted_features_share"],
            "prediction_drift_score": summary["prediction_drift_score"],
            "prediction_drifted": summary["prediction_drifted"],
            "weighted_drift": summary["weighted_drift"],
            "single_window_triggered": summary["single_window_triggered"],
            "consecutive_count": summary["consecutive_count"],
            "rule_triggered": summary["rule_triggered"],
            "rule_name": summary["rule_name"],
            "rolling_labelled_count": summary["rolling_labelled_count"],
            "rolling_auc": summary["rolling_auc"],
            "rolling_f1": summary["rolling_f1"],
            "perf_degraded": summary["perf_degraded"],
            "alert_fired": fire_alert,
            "alert_id": alert_id,
            "alert_sent": alert_sent,
            "alert_error": alert_error,
            "retrain_result": retrain_result,
            "drifted_columns": drifted_names,
            "report_path": str(report_file),
        }
        logger.info("Drift run #%d complete: %s", run_id, json.dumps(result))
        return result
    finally:
        engine.dispose()


def run_scheduler(
    interval_seconds: int = DRIFT_INTERVAL_SECONDS,
    window_size: int = DRIFT_WINDOW_SIZE,
    min_rows: int = DRIFT_MIN_ROWS,
) -> None:
    """Run drift checks on a fixed schedule until SIGINT/SIGTERM."""
    stop_event = Event()

    def _handle_stop(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s; stopping monitor loop...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    logger.info(
        "Starting Drift Watchdog monitor (interval=%ds, window_size=%d, min_rows=%d, num=%s, cat=%s)",
        interval_seconds,
        window_size,
        min_rows,
        DRIFT_NUM_METHOD,
        DRIFT_CAT_METHOD,
    )
    while not stop_event.is_set():
        try:
            run_drift_check(window_size=window_size, min_rows=min_rows, async_retrain=True)
        except Exception as exc:
            logger.exception("Drift check iteration failed: %s", exc)
        stop_event.wait(interval_seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Evidently drift monitoring job.")
    parser.add_argument("--once", action="store_true", help="Run a single drift check and exit.")
    parser.add_argument("--interval", type=int, default=DRIFT_INTERVAL_SECONDS)
    parser.add_argument("--window-size", type=int, default=DRIFT_WINDOW_SIZE)
    parser.add_argument("--min-rows", type=int, default=DRIFT_MIN_ROWS)
    args = parser.parse_args()

    if args.once:
        res = run_drift_check(window_size=args.window_size, min_rows=args.min_rows)
        print(json.dumps(res, indent=2))
        return

    run_scheduler(
        interval_seconds=args.interval,
        window_size=args.window_size,
        min_rows=args.min_rows,
    )


if __name__ == "__main__":
    main()

