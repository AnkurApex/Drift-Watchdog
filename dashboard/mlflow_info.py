"""MLflow registry aliases and API /health status helpers for the dashboard."""

from __future__ import annotations

import os
from typing import Any, Optional

import requests
import streamlit as st

from training.bootstrap import find_baseline_version
from training.config import (
    API_URL,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)


def _safe_alias_version(client: Any, model_name: str, alias: str) -> Optional[str]:
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
        return str(mv.version)
    except Exception:
        return None


@st.cache_data(ttl=10, show_spinner=False)
def fetch_registry_and_api_status(
    tracking_uri: Optional[str] = None,
    api_url: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
) -> dict[str, Any]:
    """Return live @champion/@challenger versions and FastAPI /health state."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    target_api = (api_url or os.getenv("API_URL", API_URL)).rstrip("/")

    champion_version: Optional[str] = None
    challenger_version: Optional[str] = None
    baseline_version: Optional[str] = None
    mlflow_error: Optional[str] = None
    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=uri)
        champion_version = _safe_alias_version(client, model_name, CHAMPION_ALIAS)
        challenger_version = _safe_alias_version(client, model_name, CHALLENGER_ALIAS)
        baseline_version = find_baseline_version(client, model_name=model_name)
    except Exception as exc:
        mlflow_error = str(exc)

    api_status = "unreachable"
    api_model_version: Optional[str] = None
    api_error: Optional[str] = None
    try:
        resp = requests.get(f"{target_api}/health", timeout=3.0)
        if resp.status_code == 200:
            body = resp.json()
            api_status = str(body.get("status", "unknown"))
            mv = body.get("model_version")
            api_model_version = str(mv) if mv is not None else None
            api_error = body.get("error")
        else:
            api_status = f"http_{resp.status_code}"
    except Exception as exc:
        api_error = str(exc)

    return {
        "champion_version": champion_version,
        "challenger_version": challenger_version,
        "baseline_version": baseline_version,
        "mlflow_error": mlflow_error,
        "api_status": api_status,
        "api_model_version": api_model_version,
        "api_error": api_error,
    }

