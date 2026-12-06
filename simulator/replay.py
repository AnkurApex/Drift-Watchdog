"""Replay held-out stream_pool rows to the Drift Watchdog FastAPI /predict endpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import requests

from training.config import FEATURE_COLUMNS, ID_COLUMN, NUMERIC_FEATURES, STREAM_SPLIT_PATH


def row_to_payload(
    row: dict[str, Any],
    income_multiplier: float = 1.0,
    loan_amount_multiplier: float = 1.0,
    ltv_multiplier: float = 1.0,
    credit_score_shift: float = 0.0,
    loan_type_override: str | None = None,
    request_id_prefix: str = "",
    sequence_idx: int | None = None,
) -> dict[str, Any]:
    """Convert a stream_pool row into a /predict JSON payload preserving nulls."""
    prefix = f"{request_id_prefix}-" if request_id_prefix else ""
    seq_part = f"-seq-{sequence_idx}" if sequence_idx is not None else ""
    payload: dict[str, Any] = {
        "request_id": f"{prefix}loan-{int(row[ID_COLUMN])}-idx-{int(row['stream_request_idx'])}{seq_part}"
    }
    numeric_set = set(NUMERIC_FEATURES)
    for col in FEATURE_COLUMNS:
        val = row.get(col)
        if pd.isna(val):
            payload[col] = None
        elif col in numeric_set:
            num_val = float(val)
            if col == "income" and income_multiplier != 1.0:
                num_val = round(num_val * income_multiplier, 2)
            elif col == "loan_amount" and loan_amount_multiplier != 1.0:
                num_val = round(num_val * loan_amount_multiplier, 2)
            elif col == "LTV" and ltv_multiplier != 1.0:
                num_val = round(num_val * ltv_multiplier, 4)
            elif col == "Credit_Score" and credit_score_shift != 0.0:
                num_val = max(300.0, min(900.0, num_val + credit_score_shift))
            payload[col] = num_val
        else:
            if col == "loan_type" and loan_type_override is not None:
                payload[col] = loan_type_override
            else:
                payload[col] = str(val)
    return payload


def _send_batch(
    url: str,
    payloads: list[dict[str, Any]],
    timeout: float,
) -> tuple[int, int, list[float], set[str]]:
    """Send a batch of payloads over a single persistent HTTP session."""
    succeeded = 0
    failed = 0
    latencies: list[float] = []
    versions: set[str] = set()

    with requests.Session() as session:
        for payload in payloads:
            try:
                resp = session.post(url, json=payload, timeout=timeout)
                if resp.status_code == 200:
                    body = resp.json()
                    succeeded += 1
                    latencies.append(float(body["latency_ms"]))
                    versions.add(str(body["model_version"]))
                else:
                    failed += 1
            except requests.RequestException:
                failed += 1

    return succeeded, failed, latencies, versions


def replay_stream(
    stream_path: Path = STREAM_SPLIT_PATH,
    url: str = "http://localhost:8000/predict",
    limit: int = 2000,
    offset: int = 0,
    workers: int = 4,
    timeout: float = 10.0,
    income_multiplier: float = 1.0,
    loan_amount_multiplier: float = 1.0,
    ltv_multiplier: float = 1.0,
    credit_score_shift: float = 0.0,
    loan_type_type2_prob: float | None = None,
    request_id_prefix: str = "",
    shuffle: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Replay `limit` rows from stream_pool.csv (sequential or shuffled) to /predict."""
    if not stream_path.exists():
        raise FileNotFoundError(f"Stream pool not found at {stream_path}")

    if shuffle:
        full_df = pd.read_csv(stream_path)
        df = full_df.sample(n=limit, replace=(limit > len(full_df)), random_state=seed).reset_index(drop=True)
        effective_prefix = request_id_prefix or f"shuf-{seed if seed is not None else int(time.time())}"
    else:
        df = pd.read_csv(stream_path, skiprows=range(1, offset + 1), nrows=limit)
        effective_prefix = request_id_prefix

    rng = np.random.default_rng(seed if seed is not None else 42)
    override_mask = (
        rng.random(len(df)) < float(loan_type_type2_prob)
        if loan_type_type2_prob is not None
        else np.zeros(len(df), dtype=bool)
    )
    payloads = [
        row_to_payload(
            rec,
            income_multiplier=income_multiplier,
            loan_amount_multiplier=loan_amount_multiplier,
            ltv_multiplier=ltv_multiplier,
            credit_score_shift=credit_score_shift,
            loan_type_override="type2" if override_mask[idx] else None,
            request_id_prefix=effective_prefix,
            sequence_idx=idx if shuffle else None,
        )
        for idx, rec in enumerate(df.to_dict(orient="records"))
    ]

    t0 = time.perf_counter()
    workers = max(1, workers)
    chunks = [payloads[i::workers] for i in range(workers) if payloads[i::workers]]

    total_ok = 0
    total_err = 0
    all_latencies: list[float] = []
    versions_seen: set[str] = set()

    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        futures = [pool.submit(_send_batch, url, chunk, timeout) for chunk in chunks]
        for fut in as_completed(futures):
            ok, err, lats, vers = fut.result()
            total_ok += ok
            total_err += err
            all_latencies.extend(lats)
            versions_seen.update(vers)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    summary = {
        "stream_path": str(stream_path),
        "target_url": url,
        "offset": offset,
        "requested": len(payloads),
        "succeeded": total_ok,
        "failed": total_err,
        "elapsed_s": round(elapsed, 2),
        "rps": round(total_ok / elapsed, 2),
        "latency_ms_p50": round(float(np.percentile(all_latencies, 50)), 2) if all_latencies else None,
        "latency_ms_p95": round(float(np.percentile(all_latencies, 95)), 2) if all_latencies else None,
        "model_versions_seen": sorted(versions_seen),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay stream_pool rows to /predict.")
    parser.add_argument("--url", default="http://localhost:8000/predict")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--income-multiplier", type=float, default=1.0)
    parser.add_argument("--loan-amount-multiplier", type=float, default=1.0)
    parser.add_argument("--ltv-multiplier", type=float, default=1.0)
    parser.add_argument("--credit-score-shift", type=float, default=0.0)
    parser.add_argument("--loan-type-type2-prob", type=float, default=None)
    parser.add_argument("--request-id-prefix", default="")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    result = replay_stream(
        url=args.url,
        limit=args.limit,
        offset=args.offset,
        workers=args.workers,
        timeout=args.timeout,
        income_multiplier=args.income_multiplier,
        loan_amount_multiplier=args.loan_amount_multiplier,
        ltv_multiplier=args.ltv_multiplier,
        credit_score_shift=args.credit_score_shift,
        loan_type_type2_prob=args.loan_type_type2_prob,
        request_id_prefix=args.request_id_prefix,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    if result["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

