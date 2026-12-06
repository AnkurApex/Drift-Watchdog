"""Release delayed true labels from stream_pool.csv into PostgreSQL `labels` table."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from db.logger import build_database_url
from training.config import DEFAULT_LABEL_DELAY_REQUESTS, ID_COLUMN, STREAM_SPLIT_PATH, TARGET_COLUMN

_LOAN_ID_PATTERN = re.compile(r"loan-(\d+)-idx-(\d+)")


def extract_loan_id(request_id: str) -> Optional[int]:
    """Parse original Loan_Default ID from deterministic replay request_id."""
    match = _LOAN_ID_PATTERN.search(request_id)
    if match:
        return int(match.group(1))
    return None


def release_delayed_labels(
    engine: Engine,
    stream_path: Path = STREAM_SPLIT_PATH,
    delay_requests: int = DEFAULT_LABEL_DELAY_REQUESTS,
    ignore_delay: bool = False,
    label_by_loan_id: Optional[dict[int, int]] = None,
    request_label_overrides: Optional[dict[str, int]] = None,
) -> dict[str, int]:
    """Insert delayed ground-truth labels for logged predictions that lack labels."""
    if label_by_loan_id is None:
        if not stream_path.exists():
            raise FileNotFoundError(f"Stream pool not found at {stream_path}")
        stream_df = pd.read_csv(stream_path, usecols=[ID_COLUMN, TARGET_COLUMN])
        label_by_loan_id = dict(
            zip(stream_df[ID_COLUMN].astype(int), stream_df[TARGET_COLUMN].astype(int))
        )

    with engine.connect() as conn:
        preds = conn.execute(
            text(
                """
                SELECT p.request_id, p.created_at
                FROM predictions p
                LEFT JOIN labels l ON l.request_id = p.request_id
                WHERE l.request_id IS NULL
                ORDER BY p.created_at ASC
                """
            )
        ).mappings().all()
        total_predictions = int(conn.execute(text("SELECT count(*) FROM predictions")).scalar_one())

    already_labelled = max(0, total_predictions - len(preds))
    if ignore_delay:
        eligible = preds
    else:
        target_labelled = max(0, total_predictions - delay_requests)
        need = max(0, target_labelled - already_labelled)
        eligible = preds[:need]

    to_insert: list[dict[str, object]] = []
    for row in eligible:
        req_id = str(row["request_id"])
        if request_label_overrides is not None and req_id in request_label_overrides:
            to_insert.append(
                {
                    "request_id": req_id,
                    "true_label": int(request_label_overrides[req_id]),
                }
            )
            continue
        loan_id = extract_loan_id(req_id)
        if loan_id is not None and loan_id in label_by_loan_id:
            to_insert.append(
                {
                    "request_id": req_id,
                    "true_label": int(label_by_loan_id[loan_id]),
                }
            )

    if to_insert:
        sql = text(
            """
            INSERT INTO labels (request_id, true_label)
            VALUES (:request_id, :true_label)
            ON CONFLICT (request_id) DO NOTHING
            """
        )
        with engine.begin() as conn:
            conn.execute(sql, to_insert)

    return {
        "total_predictions": total_predictions,
        "unlabelled_found": len(preds),
        "labels_inserted": len(to_insert),
    }


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Release delayed true labels to PostgreSQL.")
    parser.add_argument("--delay", type=int, default=DEFAULT_LABEL_DELAY_REQUESTS)
    parser.add_argument("--ignore-delay", action="store_true")
    args = parser.parse_args()

    db_url = build_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL / POSTGRES_* env vars must be configured.")
    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        res = release_delayed_labels(
            engine=engine,
            delay_requests=args.delay,
            ignore_delay=args.ignore_delay,
        )
        print(json.dumps(res, indent=2))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()

