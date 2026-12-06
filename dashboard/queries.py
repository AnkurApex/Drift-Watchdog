"""Read-only SQL queries returning Pandas DataFrames for the Drift Watchdog dashboard."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

IST_TZ = "Asia/Kolkata"


def to_ist_naive(series: pd.Series) -> pd.Series:
    """Convert UTC timestamps to wall-clock IST (naive datetime64) for clean Plotly axes."""
    if series.empty:
        return pd.Series(dtype="datetime64[ns]")
    dt = pd.to_datetime(series, utc=True, errors="coerce")
    return dt.dt.tz_convert(IST_TZ).dt.tz_localize(None)


def _format_ist_str(ts: Any) -> str:
    if ts is None or pd.isna(ts):
        return "n/a"
    parsed = pd.to_datetime(ts, utc=True, errors="coerce")
    if pd.isna(parsed):
        return "n/a"
    return parsed.tz_convert(IST_TZ).strftime("%Y-%m-%d %H:%M:%S IST")


@st.cache_data(ttl=10, show_spinner=False)
def query_traffic_per_minute(_engine: Engine, hours: int = 2) -> pd.DataFrame:
    """Return requests per minute over the last `hours` hours."""
    cols = ["ts", "ts_ist", "n"]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=int(hours))
    is_sqlite = _engine.dialect.name == "sqlite"

    sql = text(
        """
        SELECT strftime('%Y-%m-%d %H:%M:00', created_at) AS ts, COUNT(*) AS n
        FROM predictions
        WHERE created_at >= :cutoff
        GROUP BY 1
        ORDER BY 1
        """
        if is_sqlite
        else """
        SELECT date_trunc('minute', created_at) AS ts, count(*)::bigint AS n
        FROM predictions
        WHERE created_at >= :cutoff
        GROUP BY 1
        ORDER BY 1
        """
    )
    try:
        with _engine.connect() as conn:
            rows = conn.execute(sql, {"cutoff": cutoff}).mappings().all()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["ts_ist"] = to_ist_naive(df["ts"])
    df["n"] = df["n"].astype(int)
    return df[cols]


@st.cache_data(ttl=10, show_spinner=False)
def query_traffic_totals(_engine: Engine, hours: int = 2) -> pd.DataFrame:
    """Return overall and recent prediction counts plus latest prediction timestamp."""
    cols = ["total_requests", "recent_requests", "latest_ts", "latest_ts_ist"]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=int(hours))
    sql = text(
        """
        SELECT
            count(*) AS total_requests,
            sum(CASE WHEN created_at >= :cutoff THEN 1 ELSE 0 END) AS recent_requests,
            max(created_at) AS latest_ts
        FROM predictions
        """
    )
    try:
        with _engine.connect() as conn:
            row = conn.execute(sql, {"cutoff": cutoff}).mappings().first()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    if not row:
        return pd.DataFrame(columns=cols)
    total = int(row["total_requests"] or 0)
    recent = int(row["recent_requests"] or 0)
    latest = row["latest_ts"]
    return pd.DataFrame(
        [
            {
                "total_requests": total,
                "recent_requests": recent,
                "latest_ts": pd.to_datetime(latest, utc=True, errors="coerce") if latest is not None else pd.NaT,
                "latest_ts_ist": _format_ist_str(latest),
            }
        ],
        columns=cols,
    )


@st.cache_data(ttl=10, show_spinner=False)
def query_latency_per_minute(_engine: Engine, hours: int = 2) -> pd.DataFrame:
    """Return p50 and p95 latency (ms) per minute and model_version."""
    cols = ["ts", "ts_ist", "model_version", "p50", "p95"]
    cutoff = datetime.now(timezone.utc) - timedelta(hours=int(hours))
    is_sqlite = _engine.dialect.name == "sqlite"

    if is_sqlite:
        sql = text(
            """
            SELECT strftime('%Y-%m-%d %H:%M:00', created_at) AS ts, model_version, latency_ms
            FROM predictions
            WHERE created_at >= :cutoff
            ORDER BY 1
            """
        )
        try:
            with _engine.connect() as conn:
                rows = conn.execute(sql, {"cutoff": cutoff}).mappings().all()
        except SQLAlchemyError:
            return pd.DataFrame(columns=cols)
        if not rows:
            return pd.DataFrame(columns=cols)
        raw = pd.DataFrame([dict(r) for r in rows])
        grouped = (
            raw.groupby(["ts", "model_version"], sort=True)["latency_ms"]
            .agg(
                p50=lambda s: float(np.percentile(s.to_numpy(dtype=float), 50)),
                p95=lambda s: float(np.percentile(s.to_numpy(dtype=float), 95)),
            )
            .reset_index()
        )
        grouped["ts"] = pd.to_datetime(grouped["ts"], utc=True, errors="coerce")
        grouped["ts_ist"] = to_ist_naive(grouped["ts"])
        grouped["model_version"] = grouped["model_version"].astype(str)
        return grouped[cols]

    sql = text(
        """
        SELECT
            date_trunc('minute', created_at) AS ts,
            model_version,
            percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) AS p50,
            percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95
        FROM predictions
        WHERE created_at >= :cutoff
        GROUP BY 1, 2
        ORDER BY 1, 2
        """
    )
    try:
        with _engine.connect() as conn:
            rows = conn.execute(sql, {"cutoff": cutoff}).mappings().all()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([dict(r) for r in rows])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["ts_ist"] = to_ist_naive(df["ts"])
    df["model_version"] = df["model_version"].astype(str)
    df["p50"] = df["p50"].astype(float)
    df["p95"] = df["p95"].astype(float)
    return df[cols]


@st.cache_data(ttl=10, show_spinner=False)
def query_drift_runs(_engine: Engine, limit: int = 200) -> pd.DataFrame:
    """Return chronological drift_runs summary rows up to `limit` newest runs."""
    cols = [
        "run_id",
        "run_at",
        "run_at_ist",
        "window_start",
        "window_end",
        "row_count",
        "model_version",
        "drifted_features_count",
        "drifted_features_share",
        "prediction_drift_score",
        "prediction_drifted",
        "weighted_drift",
        "single_window_triggered",
        "consecutive_count",
        "rule_triggered",
        "rule_name",
        "rolling_labelled_count",
        "rolling_auc",
        "rolling_f1",
        "perf_degraded",
        "report_path",
    ]
    sql = text(
        """
        SELECT
            run_id, run_at, window_start, window_end, row_count, model_version,
            drifted_features_count, drifted_features_share, prediction_drift_score,
            prediction_drifted, weighted_drift, single_window_triggered,
            consecutive_count, rule_triggered, rule_name, rolling_labelled_count,
            rolling_auc, rolling_f1, perf_degraded, report_path
        FROM drift_runs
        ORDER BY window_end DESC
        LIMIT :limit
        """
    )
    try:
        with _engine.connect() as conn:
            rows = conn.execute(sql, {"limit": int(limit)}).mappings().all()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([dict(r) for r in rows])
    df["run_at"] = pd.to_datetime(df["run_at"], utc=True, errors="coerce")
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True, errors="coerce")
    df["window_end"] = pd.to_datetime(df["window_end"], utc=True, errors="coerce")
    df = df.sort_values("window_end", ascending=True).reset_index(drop=True)
    df["run_at_ist"] = to_ist_naive(df["window_end"])
    df["model_version"] = df["model_version"].astype(str)
    for bcol in ("prediction_drifted", "single_window_triggered", "rule_triggered", "perf_degraded"):
        df[bcol] = df[bcol].astype(bool)
    return df[cols]


@st.cache_data(ttl=10, show_spinner=False)
def query_latest_feature_drift(_engine: Engine) -> pd.DataFrame:
    """Return per-feature drift scores for the most recent drift run."""
    cols = [
        "run_id",
        "feature_name",
        "feature_type",
        "stat_method",
        "threshold",
        "drift_score",
        "drifted",
    ]
    sql = text(
        """
        SELECT
            f.run_id, f.feature_name, f.feature_type, f.stat_method,
            f.threshold, f.drift_score, f.drifted
        FROM feature_drift_scores f
        WHERE f.run_id = (
            SELECT run_id FROM drift_runs ORDER BY window_end DESC LIMIT 1
        )
        ORDER BY f.drift_score DESC, f.feature_name ASC
        """
    )
    try:
        with _engine.connect() as conn:
            rows = conn.execute(sql).mappings().all()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([dict(r) for r in rows])
    df["drift_score"] = df["drift_score"].astype(float)
    df["threshold"] = df["threshold"].astype(float)
    df["drifted"] = df["drifted"].astype(bool)
    return df[cols]


@st.cache_data(ttl=10, show_spinner=False)
def query_predicted_default_rate(
    _engine: Engine,
    block_size: int = 500,
    max_rows: int = 50000,
) -> pd.DataFrame:
    """Return label-free predicted positive rate per `block_size` requests over latest `max_rows`."""
    cols = ["block", "ts", "ts_ist", "predicted_default_rate", "n"]
    is_sqlite = _engine.dialect.name == "sqlite"

    sql = text(
        """
        WITH recent AS (
            SELECT created_at, prediction
            FROM predictions
            ORDER BY created_at DESC
            LIMIT :max_rows
        ),
        numbered AS (
            SELECT
                created_at,
                prediction,
                CAST((row_number() OVER (ORDER BY created_at ASC) - 1) / :block_size AS INTEGER) AS block
            FROM recent
        )
        SELECT
            block,
            min(created_at) AS ts,
            avg(CAST(prediction AS REAL)) AS predicted_default_rate,
            count(*) AS n
        FROM numbered
        GROUP BY block
        ORDER BY block
        """
        if is_sqlite
        else """
        WITH recent AS (
            SELECT created_at, prediction
            FROM predictions
            ORDER BY created_at DESC
            LIMIT :max_rows
        ),
        numbered AS (
            SELECT
                created_at,
                prediction,
                ((row_number() OVER (ORDER BY created_at ASC) - 1) / :block_size)::bigint AS block
            FROM recent
        )
        SELECT
            block,
            min(created_at) AS ts,
            avg(prediction::int)::double precision AS predicted_default_rate,
            count(*)::bigint AS n
        FROM numbered
        GROUP BY block
        ORDER BY block
        """
    )
    try:
        with _engine.connect() as conn:
            rows = conn.execute(
                sql,
                {"block_size": int(block_size), "max_rows": int(max_rows)},
            ).mappings().all()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame([dict(r) for r in rows])
    df["block"] = df["block"].astype(int)
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df["ts_ist"] = to_ist_naive(df["ts"])
    df["predicted_default_rate"] = df["predicted_default_rate"].astype(float)
    df["n"] = df["n"].astype(int)
    return df[cols]


@st.cache_data(ttl=10, show_spinner=False)
def query_events_timeline(_engine: Engine, limit: int = 100) -> pd.DataFrame:
    """Return unified alerts + model_events timeline sorted newest-first."""
    cols = [
        "ts",
        "ts_ist",
        "event_source",
        "event_type",
        "short_label",
        "details",
        "champion_version",
        "challenger_version",
        "sent",
        "send_error",
        "alert_id",
        "event_id",
    ]
    alerts_sql = text(
        """
        SELECT alert_id, created_at, episode_id, rule_name, weighted_drift, sent, send_error
        FROM alerts
        ORDER BY created_at DESC
        LIMIT :limit
        """
    )
    events_sql = text(
        """
        SELECT event_id, created_at, event_type, reason, champion_version, challenger_version, alert_id
        FROM model_events
        ORDER BY created_at DESC
        LIMIT :limit
        """
    )
    records: list[dict[str, Any]] = []
    try:
        with _engine.connect() as conn:
            alert_rows = conn.execute(alerts_sql, {"limit": int(limit)}).mappings().all()
            event_rows = conn.execute(events_sql, {"limit": int(limit)}).mappings().all()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    for a in alert_rows:
        wd = a["weighted_drift"]
        wd_txt = f", w={float(wd):.4f}" if wd is not None else ""
        records.append(
            {
                "ts": a["created_at"],
                "event_source": "alerts",
                "event_type": "alert",
                "short_label": f"Alert #{a['episode_id']}",
                "details": f"{a['rule_name']}{wd_txt}",
                "champion_version": None,
                "challenger_version": None,
                "sent": bool(a["sent"]),
                "send_error": a["send_error"],
                "alert_id": int(a["alert_id"]),
                "event_id": None,
            }
        )

    for e in event_rows:
        etype = str(e["event_type"])
        cv = e["champion_version"]
        chv = e["challenger_version"]
        if etype == "promoted":
            label = f"Promote v{cv}"
        elif etype == "rolled_back":
            label = f"Rollback v{cv}"
        elif etype == "rejected":
            label = f"Reject v{chv}"
        elif etype == "challenger_registered":
            label = f"Challenger v{chv}"
        elif etype == "needs_human_review":
            label = "Human Review"
        else:
            label = etype.replace("_", " ").title()

        records.append(
            {
                "ts": e["created_at"],
                "event_source": "model_events",
                "event_type": etype,
                "short_label": label,
                "details": e["reason"] or "",
                "champion_version": str(cv) if cv is not None else None,
                "challenger_version": str(chv) if chv is not None else None,
                "sent": None,
                "send_error": None,
                "alert_id": int(e["alert_id"]) if e["alert_id"] is not None else None,
                "event_id": int(e["event_id"]),
            }
        )

    if not records:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(records)
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.sort_values("ts", ascending=False).head(int(limit)).reset_index(drop=True)
    df["ts_ist"] = to_ist_naive(df["ts"])
    return df[cols]


@st.cache_data(ttl=10, show_spinner=False)
def query_status_summary(_engine: Engine) -> pd.DataFrame:
    """Return open episode state and latest promotion/rollback metadata."""
    cols = [
        "open_episode",
        "latest_episode_id",
        "latest_alert_at_ist",
        "last_transition_type",
        "last_transition_at_ist",
        "last_champion_version",
        "last_challenger_version",
    ]
    try:
        with _engine.connect() as conn:
            last_trans = conn.execute(
                text(
                    """
                    SELECT event_type, created_at, champion_version, challenger_version
                    FROM model_events
                    WHERE event_type IN ('promoted', 'rolled_back')
                    ORDER BY created_at DESC, event_id DESC
                    LIMIT 1
                    """
                )
            ).mappings().first()

            if last_trans is not None:
                drift_active = conn.execute(
                    text(
                        """
                        SELECT rule_triggered, perf_degraded
                        FROM drift_runs
                        WHERE run_at > :since
                        ORDER BY window_end DESC
                        LIMIT 1
                        """
                    ),
                    {"since": last_trans["created_at"]},
                ).mappings().first()
            else:
                drift_active = conn.execute(
                    text(
                        """
                        SELECT rule_triggered, perf_degraded
                        FROM drift_runs
                        ORDER BY window_end DESC
                        LIMIT 1
                        """
                    )
                ).mappings().first()

            latest_alert = conn.execute(
                text(
                    """
                    SELECT episode_id, created_at
                    FROM alerts
                    ORDER BY created_at DESC, alert_id DESC
                    LIMIT 1
                    """
                )
            ).mappings().first()
    except SQLAlchemyError:
        return pd.DataFrame(columns=cols)

    open_ep = bool(drift_active["rule_triggered"] or drift_active["perf_degraded"]) if drift_active else False
    return pd.DataFrame(
        [
            {
                "open_episode": open_ep,
                "latest_episode_id": int(latest_alert["episode_id"]) if latest_alert else 0,
                "latest_alert_at_ist": _format_ist_str(latest_alert["created_at"]) if latest_alert else "none",
                "last_transition_type": str(last_trans["event_type"]) if last_trans else "none",
                "last_transition_at_ist": _format_ist_str(last_trans["created_at"]) if last_trans else "none",
                "last_champion_version": str(last_trans["champion_version"]) if last_trans and last_trans["champion_version"] else None,
                "last_challenger_version": str(last_trans["challenger_version"]) if last_trans and last_trans["challenger_version"] else None,
            }
        ],
        columns=cols,
    )

