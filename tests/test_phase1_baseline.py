"""Tests for Phase 1 data splits, leakage guards, and baseline feature importance helpers."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training.config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CONSTANT_OR_NEAR_CONSTANT_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    LEAKED_COLUMNS,
    LEAKED_OR_CONSTANT_COLUMNS,
    NUMERIC_FEATURES,
    SENSITIVE_AUDIT_COLUMNS,
    STREAM_SPLIT_PATH,
    TARGET_COLUMN,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from training.train_baseline import extract_raw_feature_importances


def test_split_files_exist_and_are_disjoint() -> None:
    """Train, validation, and stream_pool splits must share zero IDs."""
    assert TRAIN_SPLIT_PATH.exists()
    assert VAL_SPLIT_PATH.exists()
    assert STREAM_SPLIT_PATH.exists()

    train_ids = set(pd.read_csv(TRAIN_SPLIT_PATH, usecols=[ID_COLUMN])[ID_COLUMN])
    val_ids = set(pd.read_csv(VAL_SPLIT_PATH, usecols=[ID_COLUMN])[ID_COLUMN])
    stream_ids = set(pd.read_csv(STREAM_SPLIT_PATH, usecols=[ID_COLUMN])[ID_COLUMN])

    assert len(train_ids) > 0
    assert len(val_ids) > 0
    assert len(stream_ids) > 0
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(stream_ids)
    assert val_ids.isdisjoint(stream_ids)


def test_stream_pool_has_delayed_label_metadata() -> None:
    """Stream pool keeps true labels alongside delayed release indices."""
    stream_df = pd.read_csv(STREAM_SPLIT_PATH, nrows=20)
    assert TARGET_COLUMN in stream_df.columns
    assert "stream_request_idx" in stream_df.columns
    assert "label_available_at_idx" in stream_df.columns
    assert (stream_df["label_available_at_idx"] - stream_df["stream_request_idx"] == 500).all()


def test_feature_types_and_audit_exclusions() -> None:
    """Features must drop constant/leaked columns and exclude sensitive audit attributes."""
    assert len(NUMERIC_FEATURES) == 7
    assert len(CATEGORICAL_FEATURES) == 15
    for required in ("income", "loan_amount", "Credit_Score", "LTV", "dtir1"):
        assert required in NUMERIC_FEATURES
    for dropped in LEAKED_OR_CONSTANT_COLUMNS:
        assert dropped not in FEATURE_COLUMNS
    for col in ("construction_type", "Secured_by", "Security_Type", "lump_sum_payment"):
        assert col in CONSTANT_OR_NEAR_CONSTANT_COLUMNS + LEAKED_COLUMNS
    for sensitive in SENSITIVE_AUDIT_COLUMNS:
        assert sensitive not in FEATURE_COLUMNS


def test_extract_raw_feature_importances_aggregates_ohe() -> None:
    """Aggregated raw feature importances should sum to 1.0 across raw columns."""
    df = pd.DataFrame(
        {
            "income": [30000.0, 50000.0, 80000.0, 45000.0],
            "loan_amount": [100000.0, 200000.0, 150000.0, 120000.0],
            "Region": ["North", "south", "North", "central"],
            "loan_type": ["type1", "type2", "type1", "type3"],
        }
    )
    y = pd.Series([0, 1, 0, 1])

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["income", "loan_amount"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Region", "loan_type"]),
        ]
    )
    pipe = Pipeline([("preprocessor", pre), ("classifier", LogisticRegression())])
    pipe.fit(df, y)

    importances = extract_raw_feature_importances(
        pipe,
        numeric_features=["income", "loan_amount"],
        categorical_features=["Region", "loan_type"],
    )
    assert set(importances.keys()) == {"income", "loan_amount", "Region", "loan_type"}
    assert abs(sum(importances.values()) - 1.0) < 1e-4


def test_baseline_artifacts_created() -> None:
    """Baseline summary and feature importances artifacts exist with audited features."""
    summary_path = ARTIFACTS_DIR / "baseline_summary.json"
    imp_path = ARTIFACTS_DIR / "feature_importances.json"
    assert summary_path.exists()
    assert imp_path.exists()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    importances = json.loads(imp_path.read_text(encoding="utf-8"))
    assert len(summary["runs"]) >= 3
    assert summary["champion_alias"] == "champion"
    assert set(importances.keys()) == set(FEATURE_COLUMNS)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
