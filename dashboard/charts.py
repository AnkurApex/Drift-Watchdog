"""Plotly figure builders for the Drift Watchdog monitoring dashboard."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from training.config import (
    BASELINE_AUC_MEAN,
    BASELINE_AUC_STD,
    BASELINE_F1_MEAN,
    BASELINE_F1_STD,
    DRIFT_MIN_WEIGHTED,
)

EVENT_COLORS = {
    "alert": "#d62728",
    "promoted": "#2ca02c",
    "rejected": "#ff7f0e",
    "rolled_back": "#9467bd",
    "needs_human_review": "#8c564b",
}

MARKER_EVENT_TYPES = set(EVENT_COLORS.keys())


def _empty_figure(title: str, message: str = "No data yet") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=15, color="#888888"),
    )
    fig.update_layout(
        title=title,
        height=300,
        margin=dict(l=40, r=20, t=45, b=35),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def add_event_markers(
    fig: go.Figure,
    events_df: Optional[pd.DataFrame],
    min_ts_ist: Optional[pd.Timestamp] = None,
    max_ts_ist: Optional[pd.Timestamp] = None,
) -> go.Figure:
    """Overlay vertical lines (`add_vline`) for alert, promote, reject, and rollback events."""
    if events_df is None or events_df.empty:
        return fig

    filtered = events_df[events_df["event_type"].isin(MARKER_EVENT_TYPES)].copy()
    if filtered.empty:
        return fig

    if min_ts_ist is not None and max_ts_ist is not None:
        pad = pd.Timedelta(minutes=5)
        filtered = filtered[
            (filtered["ts_ist"] >= min_ts_ist - pad) & (filtered["ts_ist"] <= max_ts_ist + pad)
        ]

    for _, row in filtered.iterrows():
        ts_val = row.get("ts_ist")
        if pd.isna(ts_val):
            continue
        ts_parsed = pd.Timestamp(ts_val)
        if ts_parsed.tzinfo is not None:
            ts_parsed = ts_parsed.tz_localize(None)
        # Plotly stores naive datetimes on date axes as UTC epoch ms internally.
        x_ms = int(ts_parsed.tz_localize("UTC").timestamp() * 1000)
        etype = str(row["event_type"])
        color = EVENT_COLORS.get(etype, "#666666")
        label = str(row.get("short_label") or etype)
        fig.add_vline(
            x=x_ms,
            line_dash="dot",
            line_width=1.5,
            line_color=color,
            annotation_text=label,
            annotation_position="top",
            annotation_font=dict(size=10, color=color),
        )
    return fig


def build_traffic_chart(
    df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Build requests-per-minute line chart labeled in IST."""
    if df.empty:
        return _empty_figure("Traffic (Requests / min)")

    fig = go.Figure(
        go.Scatter(
            x=df["ts_ist"],
            y=df["n"],
            mode="lines+markers",
            name="Requests / min",
            line=dict(color="#1f77b4", width=2),
            fill="tozeroy",
            fillcolor="rgba(31, 119, 180, 0.12)",
        )
    )
    add_event_markers(fig, events_df, df["ts_ist"].min(), df["ts_ist"].max())
    fig.update_layout(
        title="Traffic (Requests / min)",
        xaxis_title="Time (IST)",
        yaxis_title="Requests",
        height=320,
        margin=dict(l=45, r=20, t=50, b=40),
        hovermode="x unified",
    )
    return fig


def build_latency_chart(
    df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """Build p50 and p95 latency per minute grouped by model version."""
    if df.empty:
        return _empty_figure("Latency Percentiles (p50 & p95)")

    fig = go.Figure()
    palette = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
    for idx, (ver, grp) in enumerate(df.groupby("model_version", sort=True)):
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=grp["ts_ist"],
                y=grp["p50"],
                mode="lines+markers",
                name=f"v{ver} p50",
                line=dict(color=color, width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=grp["ts_ist"],
                y=grp["p95"],
                mode="lines",
                name=f"v{ver} p95",
                line=dict(color=color, width=1.8, dash="dash"),
            )
        )

    add_event_markers(fig, events_df, df["ts_ist"].min(), df["ts_ist"].max())
    fig.update_layout(
        title="Inference Latency per Minute (ms)",
        xaxis_title="Time (IST)",
        yaxis_title="Latency (ms)",
        height=320,
        margin=dict(l=45, r=20, t=50, b=40),
        hovermode="x unified",
    )
    return fig


def build_drift_chart(
    df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    min_weighted_drift: float = DRIFT_MIN_WEIGHTED,
) -> go.Figure:
    """Build drifted share, weighted drift, and prediction drift chart with rule threshold."""
    if df.empty:
        return _empty_figure("Drift Scores Over Runs")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=df["run_at_ist"],
            y=df["weighted_drift"],
            mode="lines+markers",
            name="Weighted drift",
            line=dict(color="#d95f02", width=2.2),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["run_at_ist"],
            y=df["drifted_features_share"],
            mode="lines+markers",
            name="Drifted feature share",
            line=dict(color="#1b9e77", width=1.8, dash="dot"),
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["run_at_ist"],
            y=df["prediction_drift_score"],
            mode="lines+markers",
            name="Prediction drift (Wasserstein)",
            line=dict(color="#7570b3", width=1.8),
        ),
        secondary_y=True,
    )

    # Highlight runs where an alert fired (rule_triggered or perf_degraded or matching alert timestamp)
    alert_runs = df[df["rule_triggered"] | df["perf_degraded"]]
    if not alert_runs.empty:
        fig.add_trace(
            go.Scatter(
                x=alert_runs["run_at_ist"],
                y=alert_runs["weighted_drift"],
                mode="markers",
                name="Trigger active",
                marker=dict(symbol="diamond", size=11, color="#d62728", line=dict(width=1, color="white")),
            ),
            secondary_y=False,
        )

    fig.add_hline(
        y=min_weighted_drift,
        line_dash="dash",
        line_color="#d95f02",
        annotation_text=f"Weighted threshold ({min_weighted_drift:.3f})",
        annotation_position="bottom right",
        secondary_y=False,
    )
    add_event_markers(fig, events_df, df["run_at_ist"].min(), df["run_at_ist"].max())
    fig.update_layout(
        title="Feature & Prediction Drift Over Runs",
        xaxis_title="Time (IST)",
        height=360,
        margin=dict(l=45, r=45, t=55, b=40),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Weighted Drift / Share", secondary_y=False)
    fig.update_yaxes(title_text="Prediction Drift Score", secondary_y=True)
    return fig


def build_feature_drift_bar(df: pd.DataFrame) -> go.Figure:
    """Build horizontal bar chart of the latest run's per-feature drift scores."""
    if df.empty:
        return _empty_figure("Latest Run: Per-Feature Drift Scores")

    ordered = df.sort_values("drift_score", ascending=True)
    colors = ["#d62728" if flag else "#4c78a8" for flag in ordered["drifted"]]
    run_id = int(ordered["run_id"].iloc[0])
    threshold = float(ordered["threshold"].iloc[0]) if not ordered.empty else 0.10

    fig = go.Figure(
        go.Bar(
            x=ordered["drift_score"],
            y=ordered["feature_name"],
            orientation="h",
            marker_color=colors,
            customdata=ordered[["feature_type", "stat_method", "drifted"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>Score: %{x:.4f}<br>Type: %{customdata[0]}<br>"
                "Method: %{customdata[1]}<br>Flagged: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"Threshold ({threshold:.2f})",
        annotation_position="top",
    )
    fig.update_layout(
        title=f"Latest Run (#{run_id}) Per-Feature Drift Scores",
        xaxis_title="Drift Score (Wasserstein / Jensen-Shannon)",
        yaxis_title="Feature",
        height=max(420, 22 * len(ordered)),
        margin=dict(l=140, r=25, t=50, b=40),
    )
    return fig


def build_rolling_perf_chart(
    df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    base_auc_mean: float = BASELINE_AUC_MEAN,
    base_auc_std: float = BASELINE_AUC_STD,
    base_f1_mean: float = BASELINE_F1_MEAN,
    base_f1_std: float = BASELINE_F1_STD,
) -> go.Figure:
    """Build rolling AUC and F1 chart with shaded stable baseline ± 2σ bands."""
    if df.empty or (df["rolling_auc"].isna().all() and df["rolling_f1"].isna().all()):
        return _empty_figure("Rolling AUC & F1 (Waiting for >= 500 Labels)")

    valid = df.dropna(subset=["rolling_auc", "rolling_f1"], how="all")
    fig = go.Figure()

    # Shaded ± 2σ stable baseline bands
    fig.add_hrect(
        y0=base_auc_mean - 2.0 * base_auc_std,
        y1=base_auc_mean + 2.0 * base_auc_std,
        fillcolor="rgba(31, 119, 180, 0.12)",
        line_width=0,
        annotation_text="Baseline AUC ± 2σ",
        annotation_position="top left",
    )
    fig.add_hrect(
        y0=base_f1_mean - 2.0 * base_f1_std,
        y1=base_f1_mean + 2.0 * base_f1_std,
        fillcolor="rgba(44, 160, 44, 0.12)",
        line_width=0,
        annotation_text="Baseline F1 ± 2σ",
        annotation_position="bottom left",
    )

    fig.add_trace(
        go.Scatter(
            x=valid["run_at_ist"],
            y=valid["rolling_auc"],
            mode="lines+markers",
            name="Rolling ROC-AUC",
            line=dict(color="#1f77b4", width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=valid["run_at_ist"],
            y=valid["rolling_f1"],
            mode="lines+markers",
            name="Rolling F1 (@0.5)",
            line=dict(color="#2ca02c", width=2.2),
        )
    )
    add_event_markers(fig, events_df, valid["run_at_ist"].min(), valid["run_at_ist"].max())
    fig.update_layout(
        title="Rolling Performance vs. Stable Baseline (± 2σ Shaded Band)",
        xaxis_title="Time (IST)",
        yaxis_title="Score",
        yaxis=dict(range=[0.0, 1.0]),
        height=360,
        margin=dict(l=45, r=20, t=55, b=40),
        hovermode="x unified",
    )
    return fig


def build_predicted_default_rate_chart(
    df: pd.DataFrame,
    events_df: Optional[pd.DataFrame] = None,
    baseline_rate: float = 0.2739,
) -> go.Figure:
    """Build label-free predicted default rate chart per 500-request block."""
    if df.empty:
        return _empty_figure("Predicted Default Rate (500-Request Windows)")

    fig = go.Figure(
        go.Scatter(
            x=df["ts_ist"],
            y=df["predicted_default_rate"],
            mode="lines+markers",
            name="Predicted default rate",
            line=dict(color="#e377c2", width=2.2),
            customdata=df[["block", "n"]].to_numpy(),
            hovertemplate="Time (IST): %{x}<br>Block #%{customdata[0]} (n=%{customdata[1]})<br>Rate: %{y:.2%}<extra></extra>",
        )
    )
    fig.add_hline(
        y=baseline_rate,
        line_dash="dash",
        line_color="#666666",
        annotation_text=f"Baseline ({baseline_rate:.1%})",
        annotation_position="bottom right",
    )
    add_event_markers(fig, events_df, df["ts_ist"].min(), df["ts_ist"].max())
    fig.update_layout(
        title="Predicted Default Rate per 500-Request Window (Label-Free Signal)",
        xaxis_title="Time (IST)",
        yaxis_title="Share Predicted Default",
        yaxis=dict(tickformat=".0%", range=[0.0, 1.0]),
        height=340,
        margin=dict(l=45, r=20, t=55, b=40),
    )
    return fig

