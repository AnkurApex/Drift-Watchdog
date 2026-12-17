"""Locust load test for Drift Watchdog `/predict` endpoint across logging modes."""

from __future__ import annotations

import itertools
import sys
import uuid
from pathlib import Path
from typing import Any

from locust import HttpUser, task

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_STREAM_POOL = _PROJECT_ROOT / "data" / "splits" / "stream_pool.csv"

_FALLBACK_PAYLOAD: dict[str, Any] = {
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


def _load_payloads(limit: int = 1000) -> list[dict[str, Any]]:
    if not _STREAM_POOL.exists():
        return [dict(_FALLBACK_PAYLOAD)]

    import pandas as pd

    from simulator.replay import row_to_payload

    df = pd.read_csv(_STREAM_POOL, nrows=limit)
    payloads: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        payload = row_to_payload(row.to_dict(), sequence_idx=int(idx))
        payload.pop("request_id", None)
        payloads.append(payload)
    return payloads or [dict(_FALLBACK_PAYLOAD)]


_PAYLOAD_POOL = _load_payloads()
_PAYLOAD_CYCLE = itertools.cycle(_PAYLOAD_POOL)


class PredictionUser(HttpUser):
    """Simulated client sending continuous single-application `/predict` traffic."""

    @task
    def predict_one(self) -> None:
        payload = dict(next(_PAYLOAD_CYCLE))
        payload["request_id"] = f"loadtest-{uuid.uuid4()}"
        self.client.post("/predict", json=payload, name="/predict")

