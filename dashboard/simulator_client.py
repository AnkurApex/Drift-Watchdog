"""HTTP client helpers for the Drift Watchdog simulator FastAPI service."""

from __future__ import annotations

import os
from typing import Any, Optional

import requests

from training.config import SIMULATOR_URL


def resolve_simulator_url(explicit_url: Optional[str] = None) -> str:
    """Resolve simulator base URL from argument or SIMULATOR_URL env var."""
    return (explicit_url or os.getenv("SIMULATOR_URL", SIMULATOR_URL)).rstrip("/")


def fetch_simulation_status(simulator_url: Optional[str] = None, timeout: float = 2.5) -> dict[str, Any]:
    """Fetch GET /simulate/status with graceful fallback when simulator is unreachable."""
    base = resolve_simulator_url(simulator_url)
    demo_env = os.getenv("DEMO_MODE", "false").lower() in {"1", "true", "yes"}
    fallback = {
        "demo_mode": demo_env,
        "running": False,
        "scenario": None,
        "shift_mode": None,
        "stage": "unavailable",
        "progress_rows": 0,
        "total_rows": 0,
        "labels_released": 0,
        "drift_detected": False,
        "perf_degraded": False,
        "alert_fired": False,
        "alert_id": None,
        "retrain_attempts": 0,
        "decision": None,
        "decision_metrics": None,
        "cooldown_remaining_s": 0.0,
        "elapsed_s": None,
        "error": None,
        "reachable": False,
    }
    try:
        resp = requests.get(f"{base}/simulate/status", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            data["reachable"] = True
            return data
        fallback["error"] = f"HTTP {resp.status_code}"
    except Exception as exc:
        fallback["error"] = str(exc)
    return fallback


def trigger_simulation(
    scenario: str,
    shift_mode: str = "sudden",
    total_rows: Optional[int] = None,
    simulator_url: Optional[str] = None,
    timeout: float = 5.0,
) -> tuple[bool, str, Optional[dict[str, Any]]]:
    """Call POST /simulate and return (ok, message, payload)."""
    base = resolve_simulator_url(simulator_url)
    body: dict[str, Any] = {"scenario": scenario, "shift_mode": shift_mode}
    if total_rows is not None:
        body["total_rows"] = int(total_rows)
    try:
        resp = requests.post(f"{base}/simulate", json=body, timeout=timeout)
        if resp.status_code in {200, 202}:
            return True, "Simulation started.", resp.json()
        detail = resp.json().get("detail", resp.text) if resp.content else f"HTTP {resp.status_code}"
        return False, str(detail), None
    except Exception as exc:
        return False, f"Simulator request failed: {exc}", None


def trigger_reset(
    simulator_url: Optional[str] = None,
    timeout: float = 35.0,
) -> tuple[bool, str, Optional[dict[str, Any]]]:
    """Call POST /reset and return (ok, message, payload)."""
    base = resolve_simulator_url(simulator_url)
    try:
        resp = requests.post(f"{base}/reset", timeout=timeout)
        if resp.status_code == 200:
            return True, "System reset to baseline.", resp.json()
        detail = resp.json().get("detail", resp.text) if resp.content else f"HTTP {resp.status_code}"
        return False, str(detail), None
    except Exception as exc:
        return False, f"Reset request failed: {exc}", None

