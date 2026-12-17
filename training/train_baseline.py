"""Train baseline models on the clean training split and log runs to MLflow."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from training.config import (
    ARTIFACTS_DIR,
    BASELINE_TAG_KEY,
    BASELINE_TAG_VALUE,
    CATEGORICAL_FEATURES,
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PREDICTION_THRESHOLD,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)


@dataclass(frozen=True)
class ModelSpec:
    """Definition of a baseline model candidate."""

    name: str
    estimator: Any
    params: dict[str, Any]


def build_preprocessor(
    numeric_features: list[str] = NUMERIC_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create preprocessing transformer for numeric and categorical features."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def get_baseline_specs(scale_pos_weight: float) -> list[ModelSpec]:
    """Return baseline classifier variants to compare in MLflow."""
    lr_params = {
        "max_iter": 1000,
        "class_weight": "balanced",
        "C": 1.0,
        "random_state": RANDOM_STATE,
    }
    rf_params = {
        "n_estimators": 150,
        "max_depth": 14,
        "min_samples_leaf": 5,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    xgb_params = {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.08,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    return [
        ModelSpec(
            name="logistic_regression",
            estimator=LogisticRegression(**lr_params),
            params=lr_params,
        ),
        ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(**rf_params),
            params=rf_params,
        ),
        ModelSpec(
            name="xgboost",
            estimator=XGBClassifier(**xgb_params),
            params=xgb_params,
        ),
    ]


def compute_metrics(y_true: pd.Series, y_prob: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute binary classification metrics with emphasis on F1 and ROC-AUC."""
    y_pred = (y_prob >= PREDICTION_THRESHOLD).astype(int)
    return {
        f"{prefix}_accuracy": float(accuracy_score(y_true, y_pred)),
        f"{prefix}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        f"{prefix}_roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def extract_raw_feature_importances(
    pipeline: Pipeline,
    numeric_features: list[str] = NUMERIC_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> dict[str, float]:
    """Aggregate transformed feature importances back to raw input column names."""
    preprocessor = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    if hasattr(clf, "feature_importances_"):
        raw_scores = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        raw_scores = np.abs(np.asarray(clf.coef_[0], dtype=float))
    else:
        return {}

    transformed_names = preprocessor.get_feature_names_out()
    aggregated: dict[str, float] = {col: 0.0 for col in numeric_features + categorical_features}

    for feat_name, score in zip(transformed_names, raw_scores):
        if feat_name.startswith("num__"):
            raw_col = feat_name[len("num__") :]
            if raw_col in aggregated:
                aggregated[raw_col] += float(score)
        elif feat_name.startswith("cat__"):
            suffix = feat_name[len("cat__") :]
            matched_col = next(
                (col for col in sorted(categorical_features, key=len, reverse=True) if suffix.startswith(f"{col}_")),
                None,
            )
            if matched_col is not None:
                aggregated[matched_col] += float(score)

    total = sum(aggregated.values())
    if total > 0:
        aggregated = {k: round(v / total, 6) for k, v in aggregated.items()}

    return dict(sorted(aggregated.items(), key=lambda item: item[1], reverse=True))


def train_and_log_baselines(
    train_path: Path = TRAIN_SPLIT_PATH,
    val_path: Path = VAL_SPLIT_PATH,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Train all baseline variants, log to MLflow, and tag the best model as champion."""
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"Missing split files ({train_path}, {val_path}). Run `python -m training.split_data` first."
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_val = val_df[FEATURE_COLUMNS].copy()
    # Cast numeric features to float64 so MLflow schema supports missing values at serving time.
    X_train[NUMERIC_FEATURES] = X_train[NUMERIC_FEATURES].astype("float64")
    X_val[NUMERIC_FEATURES] = X_val[NUMERIC_FEATURES].astype("float64")
    y_train = train_df[TARGET_COLUMN]
    y_val = val_df[TARGET_COLUMN]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    run_results: list[dict[str, Any]] = []

    for spec in get_baseline_specs(scale_pos_weight=scale_pos_weight):
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", spec.estimator),
            ]
        )

        with mlflow.start_run(run_name=f"baseline_{spec.name}") as run:
            pipeline.fit(X_train, y_train)

            train_probs = pipeline.predict_proba(X_train)[:, 1]
            val_probs = pipeline.predict_proba(X_val)[:, 1]

            metrics = {
                **compute_metrics(y_train, train_probs, prefix="train"),
                **compute_metrics(y_val, val_probs, prefix="val"),
            }
            importances = extract_raw_feature_importances(pipeline)

            mlflow.log_params({"model_family": spec.name, **spec.params})
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "phase": "phase_1_baseline",
                    "dataset": "Loan_Default.csv",
                    "split_rows_train": str(len(train_df)),
                    "split_rows_val": str(len(val_df)),
                }
            )

            imp_file = artifacts_dir / f"{spec.name}_feature_importances.json"
            imp_file.write_text(json.dumps(importances, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(imp_file), artifact_path="feature_importances")

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp = Path(tmp_dir)
                canon_imp = tmp / "feature_importances.json"
                canon_imp.write_text(json.dumps(importances, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(canon_imp), artifact_path="feature_importances")

                feat_ref = tmp / "feature_reference.csv"
                X_train.to_csv(feat_ref, index=False)
                mlflow.log_artifact(str(feat_ref), artifact_path="reference_data")

                pred_ref = tmp / "prediction_reference.csv"
                pd.DataFrame({"default_probability": val_probs.astype("float64")}).to_csv(
                    pred_ref, index=False
                )
                mlflow.log_artifact(str(pred_ref), artifact_path="reference_data")

            input_example = X_train.head(5)
            signature = infer_signature(input_example, pipeline.predict_proba(input_example))
            model_info = mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                serialization_format="cloudpickle",
                pip_requirements=["scikit-learn", "xgboost", "pandas", "numpy"],
                registered_model_name=REGISTERED_MODEL_NAME,
            )

            run_results.append(
                {
                    "model_family": spec.name,
                    "run_id": run.info.run_id,
                    "registered_version": model_info.registered_model_version,
                    "metrics": metrics,
                    "top_features": list(importances.items())[:8],
                    "importances": importances,
                }
            )

    best = max(run_results, key=lambda r: (r["metrics"]["val_roc_auc"], r["metrics"]["val_f1"]))
    if best["registered_version"] is not None:
        best_version = str(best["registered_version"])
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHAMPION_ALIAS,
            version=best_version,
        )
        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=best_version,
            key=BASELINE_TAG_KEY,
            value=BASELINE_TAG_VALUE,
        )

    best_imp_path = artifacts_dir / "feature_importances.json"
    best_imp_path.write_text(json.dumps(best["importances"], indent=2), encoding="utf-8")

    summary = {
        "experiment_name": experiment_name,
        "tracking_uri": tracking_uri,
        "registered_model_name": REGISTERED_MODEL_NAME,
        "champion_alias": CHAMPION_ALIAS,
        "champion_model": best["model_family"],
        "champion_version": best["registered_version"],
        "champion_run_id": best["run_id"],
        "runs": [
            {
                "model_family": r["model_family"],
                "run_id": r["run_id"],
                "registered_version": r["registered_version"],
                "val_f1": round(r["metrics"]["val_f1"], 4),
                "val_roc_auc": round(r["metrics"]["val_roc_auc"], 4),
                "val_accuracy": round(r["metrics"]["val_accuracy"], 4),
                "top_features": r["top_features"],
            }
            for r in run_results
        ],
    }
    (artifacts_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = train_and_log_baselines()
    print(json.dumps(result, indent=2))

