"""Read-only Streamlit monitoring dashboard for Drift Watchdog (layout only, no SQL)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import streamlit.components.v1 as components
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from dashboard.charts import (
    build_drift_chart,
    build_feature_drift_bar,
    build_latency_chart,
    build_predicted_default_rate_chart,
    build_rolling_perf_chart,
    build_traffic_chart,
)
from dashboard.mlflow_info import fetch_registry_and_api_status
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
from dashboard.simulator_client import (
    fetch_simulation_status,
    trigger_reset,
    trigger_simulation,
)
from training.config import REPORTS_DIR

_SCENARIO_LABELS = {
    "harmful": "Harmful drift (income x1.8, amount x1.6, LTV x1.4)",
    "harmless": "Harmless drift (income x2.5)",
    "concept": "Concept drift (LTV > 75 label flip)",
}


def resolve_database_url() -> str:
    """Resolve read-only Postgres/SQLite SQLAlchemy URL from environment variables."""
    explicit = os.getenv("DASHBOARD_DATABASE_URL") or os.getenv("DATABASE_URL")
    if explicit:
        return explicit
    user = quote_plus(os.getenv("DASHBOARD_DB_USER", "dashboard_ro"))
    password = quote_plus(os.getenv("DASHBOARD_DB_PASSWORD", "dashboard_ro_local_secret"))
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "5432")
    db_name = os.getenv("POSTGRES_DB", "drift_watchdog")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db_name}"


@st.cache_resource(show_spinner=False)
def get_engine(db_url: str) -> Engine:
    """Create a cached SQLAlchemy engine for the resolved database URL."""
    kwargs = {"pool_pre_ping": True}
    if db_url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
    return create_engine(db_url, **kwargs)


def list_evidently_reports(reports_dir: Path, limit: int = 20) -> list[Path]:
    """Return newest Evidently HTML report files up to `limit`."""
    if not reports_dir.exists() or not reports_dir.is_dir():
        return []
    files = [p for p in reports_dir.glob("*.html") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def _render_status_bar(
    registry_api: dict,
    status_df,
    totals_df,
) -> None:
    champion_ver = registry_api.get("champion_version")
    challenger_ver = registry_api.get("challenger_version")
    api_status = registry_api.get("api_status", "unreachable")
    api_model_ver = registry_api.get("api_model_version")

    open_episode = False
    latest_episode_id = 0
    latest_alert_at = "none"
    last_transition_type = "none"
    last_transition_at = "none"
    last_champ: Optional[str] = None
    last_chal: Optional[str] = None

    if not status_df.empty:
        row = status_df.iloc[0]
        open_episode = bool(row["open_episode"])
        latest_episode_id = int(row["latest_episode_id"] or 0)
        latest_alert_at = str(row["latest_alert_at_ist"])
        last_transition_type = str(row["last_transition_type"])
        last_transition_at = str(row["last_transition_at_ist"])
        last_champ = row["last_champion_version"]
        last_chal = row["last_challenger_version"]

    total_reqs = int(totals_df.iloc[0]["total_requests"]) if not totals_df.empty else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Champion (@champion)", f"v{champion_ver}" if champion_ver else "none")
        st.caption(f"Total scored rows: {total_reqs:,}")
    with c2:
        st.metric("Pending Challenger", f"v{challenger_ver}" if challenger_ver else "none")
        st.caption("MLflow @challenger alias")
    with c3:
        st.metric("API Health", api_status.upper())
        st.caption(f"/health model: v{api_model_ver}" if api_model_ver else "/health model: n/a")
    with c4:
        ep_value = f"YES (#{latest_episode_id})" if open_episode else "No"
        st.metric("Open Drift Episode", ep_value)
        st.caption(f"Latest alert: {latest_alert_at}")
    with c5:
        if last_transition_type != "none":
            ver_detail = ""
            if last_chal and last_champ:
                ver_detail = f" (v{last_champ} / v{last_chal})"
            elif last_champ:
                ver_detail = f" (v{last_champ})"
            st.metric("Last Lifecycle Event", f"{last_transition_type}{ver_detail}")
        else:
            st.metric("Last Lifecycle Event", "none")
        st.caption(f"At: {last_transition_at}")

    errs = [err for err in (registry_api.get("mlflow_error"), registry_api.get("api_error")) if err]
    if errs:
        st.warning(" | ".join(str(e) for e in errs))


@st.fragment(run_every="10s")
def render_live_monitoring(engine: Engine, window_hours: int) -> None:
    """Auto-refreshing live monitoring fragment (status, charts, and events timeline)."""
    registry_api = fetch_registry_and_api_status()
    status_df = query_status_summary(engine)
    totals_df = query_traffic_totals(engine, hours=window_hours)
    traffic_df = query_traffic_per_minute(engine, hours=window_hours)
    latency_df = query_latency_per_minute(engine, hours=window_hours)
    drift_runs_df = query_drift_runs(engine, limit=200)
    feature_drift_df = query_latest_feature_drift(engine)
    pred_rate_df = query_predicted_default_rate(engine, block_size=500, max_rows=50000)
    events_df = query_events_timeline(engine, limit=100)

    _render_status_bar(registry_api, status_df, totals_df)
    st.divider()

    col_traffic, col_latency = st.columns(2)
    with col_traffic:
        if not totals_df.empty:
            recent_reqs = int(totals_df.iloc[0]["recent_requests"])
            latest_ist = str(totals_df.iloc[0]["latest_ts_ist"])
            st.caption(f"Last {window_hours}h requests: {recent_reqs:,} | Latest row: {latest_ist}")
        st.plotly_chart(build_traffic_chart(traffic_df, events_df), use_container_width=True)
    with col_latency:
        st.caption("Per-minute inference latency percentiles grouped by served model version")
        st.plotly_chart(build_latency_chart(latency_df, events_df), use_container_width=True)

    col_drift, col_feat = st.columns([1.3, 1.0])
    with col_drift:
        st.plotly_chart(build_drift_chart(drift_runs_df, events_df), use_container_width=True)
    with col_feat:
        st.plotly_chart(build_feature_drift_bar(feature_drift_df), use_container_width=True)

    col_perf, col_rate = st.columns(2)
    with col_perf:
        st.plotly_chart(build_rolling_perf_chart(drift_runs_df, events_df), use_container_width=True)
    with col_rate:
        st.plotly_chart(build_predicted_default_rate_chart(pred_rate_df, events_df), use_container_width=True)

    st.subheader("Events Timeline")
    if events_df.empty:
        st.info("No alerts or model lifecycle events recorded yet.")
    else:
        display_cols = [
            "ts_ist",
            "event_source",
            "event_type",
            "short_label",
            "details",
            "champion_version",
            "challenger_version",
            "sent",
            "send_error",
        ]
        st.dataframe(events_df[display_cols], use_container_width=True, hide_index=True)


@st.fragment(run_every="3s")
def render_simulation_controls(baseline_version: Optional[str] = None) -> None:
    """Interactive drift simulation controls and live checklist driven by /simulate/status."""
    status = fetch_simulation_status()
    demo_enabled = bool(status.get("demo_mode"))
    reachable = bool(status.get("reachable"))
    is_running = bool(status.get("running"))
    if baseline_version is None:
        baseline_version = fetch_registry_and_api_status().get("baseline_version")

    if demo_enabled:
        st.warning("Simulated drift demo mode active — Telegram alerts are disabled.")

    with st.expander("Simulate Drift & Demo Controls", expanded=demo_enabled or is_running):
        if not reachable:
            st.caption("Simulator service unreachable (`SIMULATOR_URL`). Start simulator container to run demos.")
        elif not demo_enabled:
            st.info("Interactive simulation & reset are disabled (`DEMO_MODE=false`).")

        c_scen, c_mode, c_run, c_reset = st.columns([2.4, 1.2, 1.1, 1.1])
        with c_scen:
            scenario = st.selectbox(
                "Scenario",
                options=list(_SCENARIO_LABELS.keys()),
                format_func=lambda k: _SCENARIO_LABELS[k],
                disabled=is_running or not demo_enabled,
            )
        with c_mode:
            shift_mode = st.selectbox(
                "Shift mode",
                options=["sudden", "gradual"],
                format_func=lambda m: m.capitalize(),
                disabled=is_running or not demo_enabled,
            )
        with c_run:
            st.write("")
            run_clicked = st.button(
                "Run simulation",
                type="primary",
                use_container_width=True,
                disabled=is_running or not demo_enabled or not reachable,
            )
        with c_reset:
            st.write("")
            reset_label = f"Reset (v{baseline_version})" if baseline_version else "Reset (baseline)"
            reset_clicked = st.button(
                reset_label,
                use_container_width=True,
                disabled=is_running or not demo_enabled or not reachable,
            )

        if run_clicked:
            ok, msg, _ = trigger_simulation(scenario=scenario, shift_mode=shift_mode)
            if ok:
                st.toast(msg)
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(msg)

        if reset_clicked:
            ok, msg, _ = trigger_reset()
            if ok:
                st.toast(msg)
                st.cache_data.clear()
                st.rerun()
            else:
                st.error(msg)

        stage = str(status.get("stage") or "idle")
        if stage not in {"idle", "unavailable"} or is_running or status.get("decision"):
            total_rows = max(int(status.get("total_rows") or 0), 1)
            prog_rows = int(status.get("progress_rows") or 0)
            pct = min(1.0, prog_rows / float(total_rows))
            st.progress(pct, text=f"Stage: {stage} ({prog_rows:,} / {total_rows:,} rows | labels: {int(status.get('labels_released') or 0):,})")

            drift_hit = bool(status.get("drift_detected") or status.get("perf_degraded"))
            alert_hit = bool(status.get("alert_fired"))
            attempts = int(status.get("retrain_attempts") or 0)
            decision = status.get("decision")
            metrics = status.get("decision_metrics") or {}

            chk1, chk2, chk3, chk4, chk5 = st.columns(5)
            chk1.markdown(f"{'✅' if prog_rows >= total_rows else '⏳'} **Replaying:** {prog_rows}/{total_rows}")
            chk2.markdown(f"{'✅' if drift_hit else '⏳'} **Drift / Perf:** {'Detected' if drift_hit else 'Pending'}")
            chk3.markdown(
                f"{'✅' if alert_hit else '⏳'} **Alert:** {'#' + str(status.get('alert_id')) if alert_hit else 'None'}"
            )
            chk4.markdown(f"{'✅' if attempts > 0 else '⏳'} **Retraining:** {attempts} attempt(s)")
            if decision and decision != "none":
                f1_diff = metrics.get("f1_diff")
                ci_lo = metrics.get("ci_low")
                ci_hi = metrics.get("ci_high")
                metric_str = (
                    f" (ΔF1={f1_diff:+.3f}, CI=[{ci_lo:+.3f}, {ci_hi:+.3f}])"
                    if f1_diff is not None and ci_lo is not None and ci_hi is not None
                    else ""
                )
                chk5.markdown(f"{'✅' if decision == 'promoted' else '⚠️'} **Decision:** {decision}{metric_str}")
            else:
                chk5.markdown("⏳ **Decision:** Pending")

            if status.get("error"):
                st.error(f"Simulation error: {status['error']}")


def render_evidently_section(reports_dir: Path) -> None:
    """Render dropdown and embedded HTML viewer for Evidently drift reports."""
    st.subheader("Evidently Drift Report")
    reports = list_evidently_reports(reports_dir, limit=20)
    if not reports:
        st.info("No Evidently HTML reports generated yet.")
        return

    selected_name = st.selectbox(
        "Select drift report (newest first)",
        options=[p.name for p in reports],
        index=0,
    )
    chosen = next((p for p in reports if p.name == selected_name), reports[0])
    try:
        html_content = chosen.read_text(encoding="utf-8", errors="replace")
        components.html(html_content, height=800, scrolling=True)
    except OSError as exc:
        st.error(f"Could not read report {chosen.name}: {exc}")


def main() -> None:
    st.set_page_config(
        page_title="Drift Watchdog",
        page_icon="🛡️",
        layout="wide",
    )

    header_left, header_right = st.columns([4, 1])
    with header_left:
        st.title("Drift Watchdog — Live Monitoring")
        st.caption("Read-only operational dashboard | All chart timestamps displayed in IST (UTC+05:30)")
    with header_right:
        window_hours = st.selectbox("Traffic window", options=[2, 6, 24], index=0, format_func=lambda h: f"Last {h}h")
        if st.button("Refresh now", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    engine = get_engine(resolve_database_url())
    render_simulation_controls()
    render_live_monitoring(engine, window_hours=int(window_hours))

    st.divider()
    reports_dir = Path(os.getenv("DRIFT_REPORTS_DIR", str(REPORTS_DIR)))
    render_evidently_section(reports_dir)


if __name__ == "__main__":
    main()

