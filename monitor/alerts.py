"""Drift alert episode gating, message formatting, and Telegram delivery."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Any, Optional

import requests

logger = logging.getLogger("drift_watchdog.alerts")
_BOT_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")


def sanitize_token(text: str, token: Optional[str] = None) -> str:
    """Scrub Telegram bot tokens from error strings and logs."""
    cleaned = str(text)
    if token:
        cleaned = cleaned.replace(token, "***REDACTED***")
    cleaned = _BOT_TOKEN_RE.sub("bot***REDACTED***", cleaned)
    return cleaned


def should_alert(
    previous_triggered: bool,
    now_triggered: bool,
    open_episode: bool,
) -> bool:
    """Return True only when the rule transitions false -> true and no episode is open."""
    return (not previous_triggered) and bool(now_triggered) and (not open_episode)


def next_episode_state(
    previous_triggered: bool,
    now_triggered: bool,
    current_episode_id: int,
    open_episode: bool,
) -> tuple[bool, int, bool]:
    """Return (fire_alert, episode_id, next_open_episode) across consecutive runs."""
    if should_alert(previous_triggered, now_triggered, open_episode):
        return True, current_episode_id + 1, True
    if now_triggered and open_episode:
        return False, current_episode_id, True
    return False, current_episode_id, False


def format_message(
    rule_name: str,
    weighted_drift: float,
    top_features: list[dict[str, Any]],
    window_start: Optional[datetime],
    window_end: Optional[datetime],
    report_path: str,
    episode_id: Optional[int] = None,
    rolling_auc: Optional[float] = None,
    rolling_f1: Optional[float] = None,
    perf_degraded: bool = False,
) -> str:
    """Format a concise alert notification for Telegram or logs."""
    ep_prefix = f"[Episode #{episode_id}] " if episode_id is not None else ""
    ws = window_start.isoformat() if window_start is not None else "n/a"
    we = window_end.isoformat() if window_end is not None else "n/a"

    feat_lines = []
    for item in top_features[:5]:
        name = item.get("feature_name", "unknown")
        score = item.get("drift_score", 0.0)
        method = item.get("stat_method", "")
        feat_lines.append(f"- {name}: {score:.4f} ({method})")
    feats_block = "\n".join(feat_lines) if feat_lines else "- (none)"

    perf_line = ""
    if rolling_auc is not None or rolling_f1 is not None:
        auc_txt = f"{rolling_auc:.4f}" if rolling_auc is not None else "n/a"
        f1_txt = f"{rolling_f1:.4f}" if rolling_f1 is not None else "n/a"
        perf_line = f"\nRolling perf: AUC={auc_txt}, F1={f1_txt}, degraded={perf_degraded}"

    return (
        f"Drift Watchdog Alert {ep_prefix}\n"
        f"Rule: {rule_name}\n"
        f"Weighted drift: {weighted_drift:.4f}\n"
        f"Window (UTC): {ws} -> {we}\n"
        f"Top drifted features:\n{feats_block}"
        f"{perf_line}\n"
        f"Report: {report_path}"
    )


def send_telegram(
    token: Optional[str],
    chat_id: Optional[str],
    text: str,
    timeout: float = 5.0,
) -> tuple[bool, Optional[str]]:
    """Send an alert via Telegram Bot API; never raises on failure or missing config."""
    if not token or not chat_id:
        logger.info("Telegram credentials not configured; alert logged locally:\n%s", text)
        return False, "telegram_not_configured"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": str(chat_id), "text": text},
            timeout=timeout,
        )
        if resp.status_code != 200:
            err = sanitize_token(f"HTTP {resp.status_code}: {resp.text[:200]}", token)
            logger.warning("Telegram alert delivery failed: %s", err)
            return False, err
        body = resp.json()
        if not body.get("ok", False):
            err = sanitize_token(f"Telegram API error: {body}", token)
            logger.warning("Telegram alert delivery failed: %s", err)
            return False, err
        return True, None
    except Exception as exc:
        err = sanitize_token(str(exc), token)
        logger.warning("Telegram alert delivery exception: %s", err)
        return False, err

