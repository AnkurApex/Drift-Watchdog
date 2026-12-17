"""One-command rollback to previous @champion version plus shared API reload helper."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from db.logger import build_database_url
from training.config import (
    ADMIN_TOKEN_HEADER,
    API_URL,
    CHAMPION_ALIAS,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)
from training.retrain import log_model_event

logger = logging.getLogger("drift_watchdog.rollback")


def admin_headers(admin_token: Optional[str] = None) -> dict[str, str]:
    """Return X-Admin-Token header dict when an admin token is available."""
    token = admin_token if admin_token is not None else os.getenv("ADMIN_TOKEN", "")
    return {ADMIN_TOKEN_HEADER: token} if token else {}


def reload_and_verify_api(
    expected_version: str,
    api_url: str = API_URL,
    timeout: float = 15.0,
    admin_token: Optional[str] = None,
) -> tuple[bool, str]:
    """Call POST /reload and verify GET /health reports `expected_version`."""
    base = api_url.rstrip("/")
    try:
        reload_resp = requests.post(
            f"{base}/reload",
            headers=admin_headers(admin_token),
            timeout=timeout,
        )
        if reload_resp.status_code != 200:
            return False, f"/reload HTTP {reload_resp.status_code}: {reload_resp.text[:200]}"

        health_resp = requests.get(f"{base}/health", timeout=timeout)
        if health_resp.status_code != 200:
            return False, f"/health HTTP {health_resp.status_code}: {health_resp.text[:200]}"

        body = health_resp.json()
        reported_status = body.get("status")
        reported_version = str(body.get("model_version"))
        if reported_status != "ok" or reported_version != str(expected_version):
            return (
                False,
                f"/health mismatch: status={reported_status}, model_version={reported_version} (expected {expected_version})",
            )
        return True, "ok"
    except Exception as exc:
        return False, f"API reload/health exception: {exc}"


def rollback_champion(
    engine: Optional[Engine] = None,
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
    to_version: Optional[str] = None,
    api_url: str = API_URL,
    reason: str = "manual_rollback",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Restore @champion to its previous version, reload API, and log `rolled_back`."""
    from mlflow import MlflowClient

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    client = MlflowClient(tracking_uri=uri)

    current_mv = client.get_model_version_by_alias(model_name, champion_alias)
    current_ver = str(current_mv.version)

    target_ver = to_version or (current_mv.tags or {}).get("previous_champion_version")
    if not target_ver:
        raise ValueError(
            f"Cannot rollback v{current_ver}: no `previous_champion_version` tag found and `--to-version` not set."
        )
    target_ver = str(target_ver)

    if dry_run:
        return {
            "status": "dry_run",
            "from_version": current_ver,
            "to_version": target_ver,
            "reason": reason,
        }

    client.set_registered_model_alias(
        name=model_name,
        alias=champion_alias,
        version=target_ver,
    )
    reload_ok, reload_detail = reload_and_verify_api(target_ver, api_url=api_url)
    if not reload_ok:
        client.set_registered_model_alias(
            name=model_name,
            alias=champion_alias,
            version=current_ver,
        )
        raise RuntimeError(f"Rollback API verification failed (reverted alias to v{current_ver}): {reload_detail}")

    client.set_model_version_tag(model_name, current_ver, "rolled_back_to", target_ver)
    client.set_model_version_tag(model_name, current_ver, "rollback_reason", reason)

    if engine is not None:
        log_model_event(
            engine=engine,
            event_type="rolled_back",
            reason=reason,
            champion_version=target_ver,
            challenger_version=current_ver,
            metrics={
                "from_version": current_ver,
                "to_version": target_ver,
                "reload_verified": True,
            },
        )

    logger.info("Rolled back @%s from v%s -> v%s (%s)", champion_alias, current_ver, target_ver, reason)
    return {
        "status": "rolled_back",
        "from_version": current_ver,
        "to_version": target_ver,
        "reason": reason,
        "reload_verified": True,
    }


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Rollback @champion to its previous MLflow version.")
    parser.add_argument("--to-version", default=None, help="Explicit target version override.")
    parser.add_argument("--reason", default="manual_rollback")
    parser.add_argument("--api-url", default=os.getenv("API_URL", API_URL))
    parser.add_argument("--dry-run", action="store_true", help="Show rollback plan without changing state.")
    args = parser.parse_args()

    db_url = build_database_url()
    engine = create_engine(db_url, pool_pre_ping=True) if db_url else None
    try:
        res = rollback_champion(
            engine=engine,
            to_version=args.to_version,
            api_url=args.api_url,
            reason=args.reason,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    main()

