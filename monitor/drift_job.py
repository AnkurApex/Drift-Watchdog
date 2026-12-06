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
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import f1_score, roc_auc_score
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from db.logger import DB_COLUMN_TO_FEATURE, FEATURE_TO_DB_COLUMN, build_database_url
from monitor.alerts import format_message, next_episode_state, send_telegram
from monitor.rules import RuleParams, check_consecutive, evaluate_window, load_feature_importances
from training.config import (
    API_URL,
    ARTIFACTS_DIR,
    AUTO_PROMOTE_CHALLENGER,
    AUTO_ROLLBACK_MIN_LABELS,
    BASELINE_AUC_MEAN,
    BASELINE_AUC_STD,
    BASELINE_F1_MEAN,
    BASELINE_F1_STD,
    CATEGORICAL_FEATURES,
    CHALLENGER_ALIAS,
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
    MAX_EPISODE_RETRAIN_ATTEMPTS,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PREDICTION_THRESHOLD,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    RETRAIN_COOLDOWN_REQUESTS,
    ROLLING_PERF_ALERT_MIN_LABELS,
    ROLLING_PERF_MIN_LABELS,
    ROLLING_PERF_WINDOW,
    SIMULATE_ADVISORY_LOCK_KEY,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from training.promote import evaluate_and_promote
from training.retrain import count_requests_since_last_retrain, log_model_event, retrain_from_db
from training.rollback import rollback_champion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("drift_watchdog.monitor")
_RETRAIN_LOCK = Lock()
_MONITOR_ARTIFACTS_CACHE: dict[tuple[Any, ...], tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]] = {}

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


def resolve_champion_version(
    fallback_version: str,
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
) -> tuple[str, Optional[str]]:
    """Return active @champion `(version, run_id)` from MLflow, or `(fallback, None)`."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    try:
        client = MlflowClient(tracking_uri=uri)
        mv = client.get_model_version_by_alias(model_name, champion_alias)
        return str(mv.version), str(mv.run_id)
    except Exception as exc:
        logger.debug("Using fallback version v%s (%s)", fallback_version, exc)
        return str(fallback_version), None


def load_version_monitoring_artifacts(
    model_version: str,
    run_id: Optional[str],
    train_path: Path = TRAIN_SPLIT_PATH,
    val_path: Path = VAL_SPLIT_PATH,
    tracking_uri: Optional[str] = None,
    reports_dir: Path = REPORTS_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Load version-specific reference features, prediction reference, and importances."""
    version_cache = reports_dir / "cache" / f"v{model_version}"
    version_cache.mkdir(parents=True, exist_ok=True)
    feat_cache = version_cache / "feature_reference.csv"
    pred_cache = version_cache / "prediction_reference.csv"
    imp_cache = version_cache / "feature_importances.json"

    if run_id is not None and not (feat_cache.exists() and pred_cache.exists() and imp_cache.exists()):
        uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
        try:
            client = MlflowClient(tracking_uri=uri)
            if not feat_cache.exists():
                dl_feat = client.download_artifacts(run_id, "reference_data/feature_reference.csv")
                feat_cache.write_bytes(Path(dl_feat).read_bytes())
            if not pred_cache.exists():
                dl_pred = client.download_artifacts(run_id, "reference_data/prediction_reference.csv")
                pred_cache.write_bytes(Path(dl_pred).read_bytes())
            if not imp_cache.exists():
                dl_imp = client.download_artifacts(run_id, "feature_importances/feature_importances.json")
                imp_cache.write_bytes(Path(dl_imp).read_bytes())
        except Exception as exc:
            logger.debug("Versioned MLflow artifacts unavailable for v%s (%s); using fallbacks.", model_version, exc)

    if feat_cache.exists():
        ref_df = pd.read_csv(feat_cache, usecols=FEATURE_COLUMNS)
        ref_df[NUMERIC_FEATURES] = ref_df[NUMERIC_FEATURES].astype("float64")
    else:
        ref_df = load_feature_reference(train_path=train_path)

    if pred_cache.exists():
        pred_ref_df = pd.read_csv(pred_cache)
    else:
        pred_ref_df = load_validation_prediction_reference(
            model_version=model_version,
            val_path=val_path,
            tracking_uri=tracking_uri,
            cache_dir=reports_dir / "cache",
        )

    if imp_cache.exists():
        importances = load_feature_importances(imp_cache)
    else:
        imp_path = artifacts_dir / "feature_importances.json"
        importances = load_feature_importances(imp_path) if imp_path.exists() else {}

    return ref_df, pred_ref_df, importances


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


def _fetch_latest_champion_transition_at(engine: Engine) -> Optional[datetime]:
    """Return timestamp of the latest `promoted` or `rolled_back` event, if any."""
    try:
        with engine.connect() as conn:
            return conn.execute(
                text(
                    """
                    SELECT MAX(created_at)
                    FROM model_events
                    WHERE event_type IN ('promoted', 'rolled_back')
                    """
                )
            ).scalar_one_or_none()
    except SQLAlchemyError:
        return None


def _fetch_active_champion_perf_baselines(
    engine: Engine, active_version: str
) -> tuple[float, float]:
    """Return active champion's holdout (auc, f1) if promoted, else baseline defaults."""
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT event_type, champion_version, metrics
                    FROM model_events
                    WHERE event_type IN ('promoted', 'rolled_back')
                    ORDER BY event_id DESC
                    LIMIT 1
                    """
                )
            ).mappings().first()
        if row and row["event_type"] == "promoted" and str(row["champion_version"]) == str(active_version):
            metrics = row["metrics"] or {}
            b_auc = float(metrics.get("holdout_roc_auc", BASELINE_AUC_MEAN))
            b_f1 = float(metrics.get("holdout_f1", BASELINE_F1_MEAN))
            return b_auc, b_f1
    except SQLAlchemyError:
        pass
    return BASELINE_AUC_MEAN, BASELINE_F1_MEAN


def fetch_prior_window_hits(
    engine: Engine,
    limit: int,
    since: Optional[datetime] = None,
) -> list[bool]:
    """Read the last `limit` single-window flags in chronological order since last transition."""
    if limit <= 0:
        return []
    effective_since = since if since is not None else _fetch_latest_champion_transition_at(engine)
    with engine.connect() as conn:
        if effective_since is not None:
            rows = conn.execute(
                text(
                    """
                    SELECT single_window_triggered
                    FROM drift_runs
                    WHERE run_at > :since
                    ORDER BY window_end DESC
                    LIMIT :limit
                    """
                ),
                {"limit": limit, "since": effective_since},
            ).scalars().all()
        else:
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


def fetch_episode_state(
    engine: Engine,
    since: Optional[datetime] = None,
) -> tuple[bool, int, bool]:
    """Read previous alert state (reset after promotion/rollback) and max episode_id."""
    effective_since = since if since is not None else _fetch_latest_champion_transition_at(engine)
    with engine.connect() as conn:
        if effective_since is not None:
            row = conn.execute(
                text(
                    """
                    SELECT (rule_triggered OR perf_degraded) AS active
                    FROM drift_runs
                    WHERE run_at > :since
                    ORDER BY window_end DESC
                    LIMIT 1
                    """
                ),
                {"since": effective_since},
            ).scalar_one_or_none()
        else:
            row = conn.execute(
                text(
                    """
                    SELECT (rule_triggered OR perf_degraded) AS active
                    FROM drift_runs
                    ORDER BY window_end DESC
                    LIMIT 1
                    """
                )
            ).scalar_one_or_none()
        max_ep = conn.execute(text("SELECT COALESCE(MAX(episode_id), 0) FROM alerts")).scalar_one()
    prev_active = bool(row) if row is not None else False
    return prev_active, int(max_ep), prev_active


def compute_rolling_performance(
    engine: Engine,
    window: int = ROLLING_PERF_WINDOW,
    min_labels: int = ROLLING_PERF_MIN_LABELS,
    alert_min_labels: int = ROLLING_PERF_ALERT_MIN_LABELS,
    model_version: Optional[str] = None,
    since: Optional[datetime] = None,
    baseline_auc: float = BASELINE_AUC_MEAN,
    baseline_f1: float = BASELINE_F1_MEAN,
) -> dict[str, Any]:
    """Compute rolling AUC and F1 over the latest `window` labelled predictions."""
    conditions: list[str] = []
    params: dict[str, Any] = {"window": window}
    if model_version is not None:
        conditions.append("p.model_version = :model_version")
        params["model_version"] = str(model_version)
    if since is not None:
        conditions.append("p.created_at >= :since")
        params["since"] = since
    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    sql = text(
        f"""
        SELECT p.default_probability, l.true_label
        FROM predictions p
        INNER JOIN labels l ON l.request_id = p.request_id
        {where_sql}
        ORDER BY p.created_at DESC
        LIMIT :window
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, params).mappings().all()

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

    auc_floor = baseline_auc - 2.0 * BASELINE_AUC_STD
    f1_floor = baseline_f1 - 2.0 * BASELINE_F1_STD
    degraded = n_labels >= alert_min_labels and (
        (auc_val is not None and auc_val < auc_floor) or (f1_val < f1_floor)
    )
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


def _execute_retrain_and_gate(
    engine: Engine,
    tracking_uri: Optional[str],
    train_path: Path,
    alert_id: Optional[int],
    api_url: str = API_URL,
    auto_promote: bool = AUTO_PROMOTE_CHALLENGER,
    cooldown_requests: Optional[int] = None,
) -> dict[str, Any]:
    """Run guarded retrain and, when registered & enabled, run the promotion gate."""
    retrain_kwargs: dict[str, Any] = {
        "engine": engine,
        "tracking_uri": tracking_uri,
        "train_path": train_path,
        "alert_id": alert_id,
    }
    if cooldown_requests is not None:
        retrain_kwargs["cooldown_requests"] = int(cooldown_requests)
    retrain_res = retrain_from_db(**retrain_kwargs)
    if retrain_res.get("status") == "challenger_registered" and auto_promote:
        promo_res = evaluate_and_promote(
            engine=engine,
            tracking_uri=tracking_uri,
            api_url=api_url,
            alert_id=alert_id,
        )
        retrain_res["promotion_result"] = promo_res
    return retrain_res


def _run_retrain_async(
    database_url: str,
    tracking_uri: Optional[str],
    train_path: Path,
    alert_id: Optional[int],
    api_url: str = API_URL,
    auto_promote: bool = AUTO_PROMOTE_CHALLENGER,
) -> None:
    """Execute retraining and promotion gate in a background thread."""
    if not _RETRAIN_LOCK.acquire(blocking=False):
        logger.info("Skipping async retrain for alert #%s: retrain already in progress.", alert_id)
        return
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        _execute_retrain_and_gate(
            engine=engine,
            tracking_uri=tracking_uri,
            train_path=train_path,
            alert_id=alert_id,
            api_url=api_url,
            auto_promote=auto_promote,
        )
    except Exception as exc:
        logger.exception("Background retrain failed for alert #%s: %s", alert_id, exc)
    finally:
        if lock_conn is not None:
            try:
                lock_conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": SIMULATE_ADVISORY_LOCK_KEY},
                )
            except Exception:
                pass
            lock_conn.close()
        engine.dispose()
        _RETRAIN_LOCK.release()


def _has_pending_challenger(tracking_uri: Optional[str]) -> bool:
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    try:
        client = MlflowClient(tracking_uri=uri)
        client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHALLENGER_ALIAS)
        return True
    except Exception:
        return False


def _episode_retrain_status(engine: Engine, episode_id: int) -> tuple[Optional[int], int, bool]:
    """Return `(episode_alert_id, attempts_count, already_escalated)` for `episode_id`."""
    with engine.connect() as conn:
        alert_ids = conn.execute(
            text("SELECT alert_id FROM alerts WHERE episode_id = :ep ORDER BY alert_id ASC"),
            {"ep": episode_id},
        ).scalars().all()
        if not alert_ids:
            return None, 0, False
        attempts = int(
            conn.execute(
                text(
                    """
                    SELECT count(*)
                    FROM model_events
                    WHERE event_type = 'retrain_started'
                      AND alert_id = ANY(:aids)
                    """
                ),
                {"aids": list(alert_ids)},
            ).scalar_one()
        )
        escalated = bool(
            conn.execute(
                text(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM model_events
                        WHERE event_type = 'needs_human_review'
                          AND alert_id = ANY(:aids)
                    )
                    """
                ),
                {"aids": list(alert_ids)},
            ).scalar_one()
        )
        return int(alert_ids[0]), attempts, escalated


def maybe_auto_rollback_promoted(
    engine: Engine,
    active_version: str,
    tracking_uri: Optional[str] = None,
    api_url: str = API_URL,
    min_labels: int = AUTO_ROLLBACK_MIN_LABELS,
) -> Optional[dict[str, Any]]:
    """Roll back newly promoted champion if post-promotion rolling F1 drops > 2*sigma below holdout F1."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT event_type, champion_version, created_at, metrics
                FROM model_events
                WHERE event_type IN ('promoted', 'rolled_back')
                ORDER BY event_id DESC
                LIMIT 1
                """
            )
        ).mappings().first()

    if not row or row["event_type"] != "promoted":
        return None
    if str(row["champion_version"]) != str(active_version):
        return None

    metrics = row["metrics"] or {}
    holdout_f1 = metrics.get("holdout_f1")
    if holdout_f1 is None:
        return None

    post_perf = compute_rolling_performance(
        engine=engine,
        window=min_labels,
        min_labels=min_labels,
        model_version=str(active_version),
        since=row["created_at"],
    )
    rolling_f1 = post_perf["rolling_f1"]
    if rolling_f1 is None:
        return None

    f1_floor = float(holdout_f1) - 2.0 * BASELINE_F1_STD
    if rolling_f1 < f1_floor:
        reason = (
            f"auto_rollback_post_promotion: v{active_version} rolling_f1={rolling_f1:.4f} "
            f"< holdout_f1({float(holdout_f1):.4f})-2sigma={f1_floor:.4f}"
        )
        rb_res = rollback_champion(
            engine=engine,
            tracking_uri=tracking_uri,
            api_url=api_url,
            reason=reason,
        )
        send_telegram(
            token=os.getenv("TELEGRAM_BOT_TOKEN"),
            chat_id=os.getenv("TELEGRAM_CHAT_ID"),
            text=f"Drift Watchdog Auto-Rollback\n{reason}\nRestored v{rb_res['to_version']}",
        )
        return rb_res
    return None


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
    auto_promote: bool = AUTO_PROMOTE_CHALLENGER,
    api_url: str = API_URL,
    disable_telegram: Optional[bool] = None,
    acquire_advisory_lock: bool = True,
    reference_sample_size: Optional[int] = None,
) -> dict[str, Any]:
    """Execute one idempotent drift evaluation over the next unprocessed window."""
    db_url = database_url or build_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL / POSTGRES_* environment variables are required.")
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    telegram_disabled = (
        disable_telegram
        if disable_telegram is not None
        else os.getenv("DEMO_MODE", "false").lower() in {"1", "true", "yes"}
    )

    engine = create_engine(db_url, pool_pre_ping=True)
    lock_conn = None
    try:
        if acquire_advisory_lock and engine.dialect.name == "postgresql":
            lock_conn = engine.connect()
            got_lock = bool(
                lock_conn.execute(
                    text("SELECT pg_try_advisory_lock(:key)"),
                    {"key": SIMULATE_ADVISORY_LOCK_KEY},
                ).scalar_one()
            )
            if not got_lock:
                logger.info("Skipping drift check: advisory lock %s held by active simulation.", SIMULATE_ADVISORY_LOCK_KEY)
                return {"status": "skipped", "reason": "simulation_lock_active"}

        ensure_drift_tables(engine)
        window = fetch_unprocessed_window(engine, window_size=window_size, min_rows=min_rows)
        if window is None:
            return {"status": "skipped", "reason": "insufficient_new_rows"}

        current_df, window_start, window_end, window_model_version = window
        active_version, active_run_id = resolve_champion_version(
            window_model_version, tracking_uri=tracking_uri
        )
        cache_key = (
            str(active_version),
            str(active_run_id),
            str(train_path),
            str(val_path),
            str(reports_dir),
            reference_sample_size,
        )
        cached_artifacts = _MONITOR_ARTIFACTS_CACHE.get(cache_key)
        if cached_artifacts is not None:
            reference_df, pred_ref_df, importances = cached_artifacts
        else:
            reference_df, pred_ref_df, importances = load_version_monitoring_artifacts(
                model_version=active_version,
                run_id=active_run_id,
                train_path=train_path,
                val_path=val_path,
                tracking_uri=tracking_uri,
                reports_dir=reports_dir,
            )
            if reference_sample_size is not None and reference_sample_size > 0:
                if len(reference_df) > reference_sample_size:
                    reference_df = reference_df.sample(n=reference_sample_size, random_state=42)
                if pred_ref_df is not None and len(pred_ref_df) > reference_sample_size:
                    pred_ref_df = pred_ref_df.sample(n=reference_sample_size, random_state=42)
            _MONITOR_ARTIFACTS_CACHE[cache_key] = (reference_df, pred_ref_df, importances)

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
        last_transition_at = _fetch_latest_champion_transition_at(engine)
        prior_hits = fetch_prior_window_hits(
            engine,
            limit=max(rule_params.consecutive_windows - 1, 0),
            since=last_transition_at,
        )
        prev_triggered, current_episode_id, open_episode = fetch_episode_state(
            engine, since=last_transition_at
        )
        consecutive_count, rule_triggered = check_consecutive(
            prior_hits + [eval_res.window_passed_single],
            rule_params.consecutive_windows,
        )
        base_auc, base_f1 = _fetch_active_champion_perf_baselines(engine, active_version)
        rolling_perf = compute_rolling_performance(
            engine,
            model_version=active_version if last_transition_at is not None else None,
            since=last_transition_at,
            baseline_auc=base_auc,
            baseline_f1=base_f1,
        )
        alert_condition = bool(rule_triggered or rolling_perf["perf_degraded"])
        effective_rule_name = rule_params.name
        if rolling_perf["perf_degraded"] and not rule_triggered:
            effective_rule_name = "rolling_performance_guard"
        elif rolling_perf["perf_degraded"] and rule_triggered:
            effective_rule_name = f"{rule_params.name}+perf_degraded"

        summary.update(
            {
                "weighted_drift": eval_res.weighted_drift,
                "single_window_triggered": eval_res.window_passed_single,
                "consecutive_count": consecutive_count,
                "rule_triggered": rule_triggered,
                "rule_name": effective_rule_name,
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
            model_version=active_version,
            summary=summary,
            feature_rows=feature_rows,
            report_path=str(report_file),
        )

        auto_rollback_result = maybe_auto_rollback_promoted(
            engine=engine,
            active_version=active_version,
            tracking_uri=tracking_uri,
            api_url=api_url,
        )

        fire_alert, episode_id, next_open_episode = next_episode_state(
            previous_triggered=prev_triggered,
            now_triggered=alert_condition,
            current_episode_id=current_episode_id,
            open_episode=open_episode,
        )
        alert_id: Optional[int] = None
        alert_sent = False
        alert_error: Optional[str] = None
        retrain_result: Optional[dict[str, Any]] = None

        if auto_rollback_result is not None:
            retrain_result = {"status": "auto_rolled_back", "rollback": auto_rollback_result}
        elif fire_alert:
            top_feats = sorted(
                [r for r in feature_rows if r["drifted"] and r["feature_type"] != "prediction"],
                key=lambda r: float(r["drift_score"]),
                reverse=True,
            )[:5]
            msg = format_message(
                rule_name=effective_rule_name,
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
            if telegram_disabled:
                alert_sent, alert_error = False, "telegram_disabled_demo_mode"
            else:
                alert_sent, alert_error = send_telegram(
                    token=os.getenv("TELEGRAM_BOT_TOKEN"),
                    chat_id=os.getenv("TELEGRAM_CHAT_ID"),
                    text=msg,
                )
            alert_id = store_alert(
                engine=engine,
                run_id=run_id,
                episode_id=episode_id,
                rule_name=effective_rule_name,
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
                        args=(db_url, tracking_uri, train_path, alert_id, api_url, auto_promote),
                        daemon=True,
                    ).start()
                    retrain_result = {"status": "retrain_dispatched_async", "alert_id": alert_id}
                else:
                    retrain_result = _execute_retrain_and_gate(
                        engine=engine,
                        tracking_uri=tracking_uri,
                        train_path=train_path,
                        alert_id=alert_id,
                        api_url=api_url,
                        auto_promote=auto_promote,
                    )
        elif trigger_retrain and next_open_episode and episode_id > 0:
            ep_alert_id, attempts, escalated = _episode_retrain_status(engine, episode_id)
            req_since = count_requests_since_last_retrain(engine)
            cooldown_ready = req_since is None or req_since >= RETRAIN_COOLDOWN_REQUESTS
            if cooldown_ready and not _has_pending_challenger(tracking_uri):
                if attempts < MAX_EPISODE_RETRAIN_ATTEMPTS:
                    if async_retrain:
                        Thread(
                            target=_run_retrain_async,
                            args=(db_url, tracking_uri, train_path, ep_alert_id, api_url, auto_promote),
                            daemon=True,
                        ).start()
                        retrain_result = {"status": "episode_retry_dispatched_async", "alert_id": ep_alert_id}
                    else:
                        retrain_result = _execute_retrain_and_gate(
                            engine=engine,
                            tracking_uri=tracking_uri,
                            train_path=train_path,
                            alert_id=ep_alert_id,
                            api_url=api_url,
                            auto_promote=auto_promote,
                        )
                elif not escalated:
                    esc_msg = (
                        f"Drift Watchdog [Episode #{episode_id}] NEEDS HUMAN REVIEW\n"
                        f"Rule: {effective_rule_name}\n"
                        f"Completed {attempts} retrain attempts without promoting a recovery model."
                    )
                    if not telegram_disabled:
                        send_telegram(
                            token=os.getenv("TELEGRAM_BOT_TOKEN"),
                            chat_id=os.getenv("TELEGRAM_CHAT_ID"),
                            text=esc_msg,
                        )
                    log_model_event(
                        engine=engine,
                        event_type="needs_human_review",
                        reason=f"max_episode_retrain_attempts_reached ({attempts})",
                        champion_version=active_version,
                        alert_id=ep_alert_id,
                    )
                    retrain_result = {"status": "needs_human_review", "episode_id": episode_id}

        drifted_names = [r["feature_name"] for r in feature_rows if r["drifted"]]
        result = {
            "status": "completed",
            "run_id": run_id,
            "row_count": len(current_df),
            "model_version": active_version,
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
        if lock_conn is not None:
            try:
                lock_conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": SIMULATE_ADVISORY_LOCK_KEY},
                )
            except Exception:
                pass
            lock_conn.close()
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

