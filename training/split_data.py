"""Create a clean, stratified 3-way split (train / validation / held-out stream pool)."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split

from training.config import (
    DEFAULT_LABEL_DELAY_REQUESTS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    LEAKED_OR_CONSTANT_COLUMNS,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    REQUIRED_NON_NULL_COLUMNS,
    SENSITIVE_AUDIT_COLUMNS,
    SPLIT_MANIFEST_PATH,
    SPLITS_DIR,
    STREAM_FRACTION,
    STREAM_SPLIT_PATH,
    TARGET_COLUMN,
    TRAIN_FRACTION,
    TRAIN_SPLIT_PATH,
    VAL_FRACTION,
    VAL_SPLIT_PATH,
)


def clean_raw_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove leaked/constant columns and rows with missing core numeric values."""
    drop_cols = [c for c in LEAKED_OR_CONSTANT_COLUMNS if c in df.columns]
    cleaned = df.drop(columns=drop_cols).dropna(subset=REQUIRED_NON_NULL_COLUMNS).copy()
    keep_cols = [ID_COLUMN] + FEATURE_COLUMNS + SENSITIVE_AUDIT_COLUMNS + [TARGET_COLUMN]
    return cleaned[keep_cols].reset_index(drop=True)


def split_dataset(
    raw_path: Path = RAW_DATASET_PATH,
    output_dir: Path = SPLITS_DIR,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Split Loan_Default.csv into disjoint train, validation, and stream_pool CSVs."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found at {raw_path}")

    if abs((TRAIN_FRACTION + VAL_FRACTION + STREAM_FRACTION) - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1.0")

    raw_df = pd.read_csv(raw_path)
    df = clean_raw_dataset(raw_df)

    # First split off train (60%), leaving temp (40%) for validation + stream_pool.
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_FRACTION + STREAM_FRACTION),
        stratify=df[TARGET_COLUMN],
        random_state=random_state,
    )

    val_ratio_of_temp = VAL_FRACTION / (VAL_FRACTION + STREAM_FRACTION)
    val_df, stream_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_ratio_of_temp),
        stratify=temp_df[TARGET_COLUMN],
        random_state=random_state,
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    stream_df = stream_df.reset_index(drop=True)

    # Annotate stream pool with request sequence order and delayed label availability index.
    stream_df["stream_request_idx"] = range(len(stream_df))
    stream_df["label_available_at_idx"] = (
        stream_df["stream_request_idx"] + DEFAULT_LABEL_DELAY_REQUESTS
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / TRAIN_SPLIT_PATH.name, index=False)
    val_df.to_csv(output_dir / VAL_SPLIT_PATH.name, index=False)
    stream_df.to_csv(output_dir / STREAM_SPLIT_PATH.name, index=False)

    manifest = {
        "source_file": raw_path.name,
        "raw_rows": int(len(raw_df)),
        "raw_positive_rate": round(float(raw_df[TARGET_COLUMN].mean()), 4),
        "cleaned_rows": int(len(df)),
        "cleaned_positive_rate": round(float(df[TARGET_COLUMN].mean()), 4),
        "dropped_columns": LEAKED_OR_CONSTANT_COLUMNS,
        "sensitive_audit_columns": SENSITIVE_AUDIT_COLUMNS,
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "random_state": random_state,
        "label_delay_requests": DEFAULT_LABEL_DELAY_REQUESTS,
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "positive_rate": round(float(train_df[TARGET_COLUMN].mean()), 4),
            },
            "val": {
                "rows": int(len(val_df)),
                "positive_rate": round(float(val_df[TARGET_COLUMN].mean()), 4),
            },
            "stream_pool": {
                "rows": int(len(stream_df)),
                "positive_rate": round(float(stream_df[TARGET_COLUMN].mean()), 4),
            },
        },
    }
    (output_dir / SPLIT_MANIFEST_PATH.name).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    summary = split_dataset()
    print(json.dumps(summary, indent=2))

