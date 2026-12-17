"""Tests for Phase 1 data splits, leakage guards, and baseline feature importance helpers."""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from training.bootstrap import bootstrap_registry, find_baseline_version
from training.config import (
    ARTIFACTS_DIR,
    BASELINE_TAG_KEY,
    BASELINE_TAG_VALUE,
    CATEGORICAL_FEATURES,
    CHAMPION_ALIAS,
    CONSTANT_OR_NEAR_CONSTANT_COLUMNS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    LEAKED_COLUMNS,
    LEAKED_OR_CONSTANT_COLUMNS,
    NUMERIC_FEATURES,
    REGISTERED_MODEL_NAME,
    SENSITIVE_AUDIT_COLUMNS,
    STREAM_SPLIT_PATH,
    TARGET_COLUMN,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from training.split_data import split_dataset
from training.train_baseline import extract_raw_feature_importances


@pytest.mark.skipif(not TRAIN_SPLIT_PATH.exists(), reason="Local split CSVs not present (gitignored)")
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


@pytest.mark.skipif(not STREAM_SPLIT_PATH.exists(), reason="Local stream_pool.csv not present (gitignored)")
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


@pytest.mark.skipif(
    not (ARTIFACTS_DIR / "baseline_summary.json").exists(),
    reason="Local baseline artifacts not present (gitignored)",
)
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


def _make_synthetic_raw_csv(path: Path, n: int = 120) -> None:
    rng = np.random.default_rng(42)
    data = {
        ID_COLUMN: np.arange(1, n + 1),
        "year": [2019] * n,
        "construction_type": ["sb"] * n,
        "Secured_by": ["home"] * n,
        "Security_Type": ["direct"] * n,
        "rate_of_interest": rng.uniform(3.0, 6.0, n),
        "Interest_rate_spread": rng.uniform(0.1, 1.0, n),
        "Upfront_charges": rng.uniform(0.0, 500.0, n),
        "lump_sum_payment": ["not_lpsm"] * n,
        "Gender": rng.choice(["Male", "Female"], n),
        "age": rng.choice(["25-34", "35-44", "45-54"], n),
        "loan_amount": rng.uniform(50_000, 400_000, n),
        "term": rng.choice([180.0, 360.0], n),
        "property_value": rng.uniform(80_000, 550_000, n),
        "income": rng.uniform(2_500, 14_000, n),
        "Credit_Score": rng.uniform(550, 820, n),
        "LTV": rng.uniform(45, 92, n),
        "dtir1": rng.uniform(18, 52, n),
        "loan_limit": rng.choice(["cf", "ncf"], n),
        "approv_in_adv": rng.choice(["pre", "nopre"], n),
        "loan_type": rng.choice(["type1", "type2"], n),
        "loan_purpose": rng.choice(["p1", "p2"], n),
        "Credit_Worthiness": rng.choice(["l1", "l2"], n),
        "open_credit": rng.choice(["nopc", "opc"], n),
        "business_or_commercial": rng.choice(["nob/c", "b/c"], n),
        "Neg_ammortization": rng.choice(["not_neg", "neg_amm"], n),
        "interest_only": rng.choice(["not_int", "int_only"], n),
        "occupancy_type": rng.choice(["pr", "sr"], n),
        "total_units": rng.choice(["1U", "2U"], n),
        "credit_type": rng.choice(["EXP", "CRIF"], n),
        "co-applicant_credit_type": rng.choice(["CIB", "EXP"], n),
        "submission_of_application": rng.choice(["to_inst", "not_inst"], n),
        "Region": rng.choice(["North", "south"], n),
        TARGET_COLUMN: rng.choice([0, 1], n, p=[0.75, 0.25]),
    }
    pd.DataFrame(data).to_csv(path, index=False)


def test_synthetic_split_dataset_and_idempotent_bootstrap(tmp_path: Path) -> None:
    """Synthetic split creates disjoint sets, and bootstrap_registry is idempotent on repeat runs."""
    from mlflow import MlflowClient

    raw_csv = tmp_path / "raw.csv"
    _make_synthetic_raw_csv(raw_csv, n=120)
    splits_dir = tmp_path / "splits"
    artifacts_dir = tmp_path / "artifacts"

    manifest = split_dataset(raw_path=raw_csv, output_dir=splits_dir, random_state=42)
    assert manifest["cleaned_rows"] == 120
    train_ids = set(pd.read_csv(splits_dir / "train.csv")[ID_COLUMN])
    val_ids = set(pd.read_csv(splits_dir / "val.csv")[ID_COLUMN])
    stream_ids = set(pd.read_csv(splits_dir / "stream_pool.csv")[ID_COLUMN])
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(stream_ids) and val_ids.isdisjoint(stream_ids)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow_bootstrap.db').as_posix()}"
    first = bootstrap_registry(
        tracking_uri=tracking_uri,
        train_path=splits_dir / "train.csv",
        val_path=splits_dir / "val.csv",
        raw_path=raw_csv,
        splits_dir=splits_dir,
        artifacts_dir=artifacts_dir,
    )
    assert first["status"] == "bootstrapped"
    assert first["trained"] is True

    client = MlflowClient(tracking_uri=tracking_uri)
    versions_after_first = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    assert len(versions_after_first) == 3
    baseline_ver = find_baseline_version(client, REGISTERED_MODEL_NAME)
    assert baseline_ver == first["baseline_version"]
    champ_mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    assert str(champ_mv.version) == str(baseline_ver)
    assert (champ_mv.tags or {}).get(BASELINE_TAG_KEY) == BASELINE_TAG_VALUE

    second = bootstrap_registry(
        tracking_uri=tracking_uri,
        train_path=splits_dir / "train.csv",
        val_path=splits_dir / "val.csv",
        raw_path=raw_csv,
        splits_dir=splits_dir,
        artifacts_dir=artifacts_dir,
    )
    assert second["status"] == "already_bootstrapped"
    assert second["trained"] is False
    assert second["baseline_version"] == baseline_ver
    versions_after_second = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    assert len(versions_after_second) == 3


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
