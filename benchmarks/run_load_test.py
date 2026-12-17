"""Automated 3-mode Locust load-test runner for Drift Watchdog /predict."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
OUT_DIR = PROJECT_ROOT / "docs" / "load_test"
API_HEALTH = "http://127.0.0.1:8000/health"
API_PREDICT = "http://127.0.0.1:8000/predict"


def _wait_api_mode(expected_mode: str, timeout_s: float = 60.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            resp = requests.get(API_HEALTH, timeout=3.0)
            if resp.status_code == 200:
                body = resp.json()
                mode = (body.get("logging_stats") or {}).get("mode")
                if body.get("status") == "ok" and mode == expected_mode:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"API did not become healthy with logging mode={expected_mode!r} within {timeout_s}s")


def _warmup(n: int = 20) -> None:
    payload_base = {
        "loan_amount": 296500.0,
        "term": 360.0,
        "property_value": 418000.0,
        "income": 5760.0,
        "Credit_Score": 710.0,
        "LTV": 70.93,
        "dtir1": 38.0,
        "loan_limit": "cf",
        "approv_in_adv": "nopre",
        "loan_type": "type1",
        "loan_purpose": "p1",
        "Credit_Worthiness": "l1",
        "open_credit": "nopc",
        "business_or_commercial": "nob/c",
        "Neg_ammortization": "not_neg",
        "interest_only": "not_int",
        "occupancy_type": "pr",
        "total_units": "1U",
        "credit_type": "EXP",
        "co-applicant_credit_type": "CIB",
        "submission_of_application": "to_inst",
        "Region": "south",
    }

    for idx in range(n):
        payload = dict(payload_base, request_id=f"loadtest-warmup-{idx}")
        resp = requests.post(API_PREDICT, json=payload, timeout=10.0)
        resp.raise_for_status()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["docker", "compose", "stop", "monitor"], cwd=PROJECT_ROOT, check=True)

    try:
        for mode in ("sync", "background", "off"):
            print(f"\n=== Running Locust load test: PREDICTION_LOGGING_MODE={mode} ===")
            env = {**os.environ, "PREDICTION_LOGGING_MODE": mode}
            subprocess.run(
                ["docker", "compose", "up", "-d", "--force-recreate", "api"],
                cwd=PROJECT_ROOT,
                env=env,
                check=True,
            )
            _wait_api_mode(mode)
            _warmup(20)

            csv_prefix = str(OUT_DIR / mode)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "locust",
                    "-f",
                    str(PROJECT_ROOT / "benchmarks" / "locustfile.py"),
                    "--host",
                    "http://127.0.0.1:8000",
                    "--users",
                    "10",
                    "--spawn-rate",
                    "5",
                    "--run-time",
                    "30s",
                    "--headless",
                    "--only-summary",
                    "--csv",
                    csv_prefix,
                ],
                cwd=PROJECT_ROOT,
                check=True,
            )
    finally:
        # Restore default background logging mode and clean loadtest rows.
        env = {**os.environ, "PREDICTION_LOGGING_MODE": "background"}
        subprocess.run(
            ["docker", "compose", "up", "-d", "--force-recreate", "api"],
            cwd=PROJECT_ROOT,
            env=env,
            check=False,
        )
        _wait_api_mode("background")
        try:
            from dotenv import load_dotenv
            from sqlalchemy import create_engine, text

            from db.logger import build_database_url

            load_dotenv(PROJECT_ROOT / ".env")
            db_url = build_database_url()
            if db_url:
                if db_url.startswith("postgresql://"):
                    db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)
                eng = create_engine(db_url)
                with eng.begin() as conn:
                    conn.execute(text("DELETE FROM predictions WHERE request_id LIKE 'loadtest-%'"))
                eng.dispose()
        except Exception as exc:
            print(f"Warning: could not clean loadtest rows: {exc}")
        subprocess.run(["docker", "compose", "up", "-d", "monitor"], cwd=PROJECT_ROOT, check=False)


if __name__ == "__main__":
    main()

