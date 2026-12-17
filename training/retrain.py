"""Automated challenger retraining pipeline with labelled-data & cooldown guards."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy import text
from sqlalchemy.engine import Engine
from xgboost import XGBClassifier

from db.logger import DB_COLUMN_TO_FEATURE, FEATURE_TO_DB_COLUMN
from training.config import (
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    DRIFT_WINDOW_SIZE,
    FEATURE_COLUMNS,
    ID_COLUMN,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PREDICTION_THRESHOLD,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    RETRAIN_COOLDOWN_REQUESTS,
    RETRAIN_EXPERIMENT_NAME,
    RETRAIN_HOLDOUT_FRAC,
    RETRAIN_MIN_LABELLED,
    RETRAIN_OLD_SAMPLE,
    RETRAIN_RECENT_ROWS,
    RETRAIN_RECENT_WEIGHT,
    TARGET_COLUMN,
    TRAIN_SPLIT_PATH,
)
from training.train_baseline import build_preprocessor, compute_metrics, extract_raw_feature_importances

logger = logging.getLogger("drift_watchdog.retrain")
_LOAN_ID_PATTERN = re.compile(r"loan-(\d+)-idx-(\d+)")


def _extract_loan_id(request_id: str) -> Optional[int]:
    match = _LOAN_ID_PATTERN.search(request_id)
    return int(match.group(1)) if match else None


def check_guards(
    n_labelled: int,
    requests_since_last_retrain: Optional[int],
    min_labelled: int = RETRAIN_MIN_LABELLED,
    cooldown_requests: int = RETRAIN_COOLDOWN_REQUESTS,
) -> tuple[bool, str]:
    """Verify minimum labelled-row count and request cooldown before retraining."""
    if n_labelled < min_labelled:
        return False, f"insufficient_labelled_rows: {n_labelled} < {min_labelled}"
    if (
        requests_since_last_retrain is not None
        and requests_since_last_retrain < cooldown_requests
    ):
        return (
            False,
            f"cooldown_active: {requests_since_last_retrain} < {cooldown_requests} requests since last retrain",
        )
    return True, "ok"


def _resolve_loan_group(row: pd.Series, fallback_idx: int) -> str:
    """Return canonical LoanID group key so repeated replays never span train and holdout."""
    if ID_COLUMN in row.index and pd.notna(row[ID_COLUMN]):
        return f"loan:{int(row[ID_COLUMN])}"
    if "loan_id" in row.index and pd.notna(row["loan_id"]):
        return f"loan:{int(row['loan_id'])}"
    if "request_id" in row.index and pd.notna(row["request_id"]):
        req_id = str(row["request_id"])
        loan_id = _extract_loan_id(req_id)
        if loan_id is not None:
            return f"loan:{loan_id}"
        return f"row:{req_id}"
    return f"pos:{fallback_idx}"


def build_training_set(
    recent_df: pd.DataFrame,
    old_train_df: pd.DataFrame,
    holdout_frac: float = RETRAIN_HOLDOUT_FRAC,
    old_sample_size: int = RETRAIN_OLD_SAMPLE,
    recent_weight: float = RETRAIN_RECENT_WEIGHT,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Group-aware time split by LoanID: newest `holdout_frac` groups to holdout; zero overlap in train."""
    if not (0.0 < holdout_frac < 1.0):
        raise ValueError("holdout_frac must be between 0 and 1")
    if len(recent_df) < 2:
        raise ValueError("recent_df must contain at least 2 rows to split holdout")

    ordered = recent_df.copy()
    if "created_at" in ordered.columns:
        sort_cols = ["created_at", "request_id"] if "request_id" in ordered.columns else ["created_at"]
        ordered = ordered.sort_values(sort_cols, ascending=True).reset_index(drop=True)
    else:
        ordered = ordered.reset_index(drop=True)

    ordered["_group_key"] = [
        _resolve_loan_group(ordered.iloc[i], i) for i in range(len(ordered))
    ]
    ordered["_pos"] = np.arange(len(ordered))

    # Order unique LoanID groups by their latest arrival time ascending
    if "created_at" in ordered.columns:
        group_order = (
            ordered.groupby("_group_key", sort=False)
            .agg(last_ts=("created_at", "max"), last_pos=("_pos", "max"))
            .sort_values(["last_ts", "last_pos"], ascending=True)
        )
    else:
        group_order = (
            ordered.groupby("_group_key", sort=False)
            .agg(last_pos=("_pos", "max"))
            .sort_values("last_pos", ascending=True)
        )

    n_groups = len(group_order)
    if n_groups < 2:
        raise ValueError("recent_df must contain at least 2 distinct LoanID groups for holdout split")

    holdout_group_n = max(1, min(n_groups - 1, int(round(n_groups * holdout_frac))))
    holdout_groups = set(group_order.index[-holdout_group_n:])

    recent_train = ordered.loc[~ordered["_group_key"].isin(holdout_groups)].copy()
    # Keep the newest observation per holdout LoanID so holdout loans have unit weight in evaluation
    holdout_df = (
        ordered.loc[ordered["_group_key"].isin(holdout_groups)]
        .drop_duplicates(subset=["_group_key"], keep="last")
        .sort_values("_pos", ascending=True)
        .drop(columns=["_group_key", "_pos"])
        .reset_index(drop=True)
    )
    recent_train = recent_train.drop(columns=["_group_key", "_pos"]).reset_index(drop=True)

    holdout_ids = (
        holdout_df["request_id"].astype(str).tolist()
        if "request_id" in holdout_df.columns
        else [str(i) for i in holdout_df.index.tolist()]
    )

    sample_n = min(int(old_sample_size), len(old_train_df))
    old_sample = (
        old_train_df.sample(n=sample_n, random_state=random_state).copy()
        if sample_n > 0
        else old_train_df.iloc[0:0].copy()
    )

    keep_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    recent_part = recent_train[keep_cols].copy()
    recent_part["_sample_weight"] = float(recent_weight)
    old_part = old_sample[keep_cols].copy()
    old_part["_sample_weight"] = 1.0

    combined = pd.concat([recent_part, old_part], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    combined[NUMERIC_FEATURES] = combined[NUMERIC_FEATURES].astype("float64")
    holdout_df[NUMERIC_FEATURES] = holdout_df[NUMERIC_FEATURES].astype("float64")
    return combined, holdout_df, holdout_ids


def _parse_scalar(val: str) -> Any:
    """Convert MLflow stringified hyperparameter values back to Python scalars."""
    low = val.strip().lower()
    if low == "none":
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        if "." not in val and "e" not in low:
            return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def build_estimator_from_params(
    raw_params: dict[str, Any],
    scale_pos_weight: float,
) -> tuple[str, Any, dict[str, Any]]:
    """Reconstruct estimator family and hyperparameters from the champion MLflow run."""
    parsed = {k: (_parse_scalar(v) if isinstance(v, str) else v) for k, v in raw_params.items()}
    family = str(parsed.get("model_family", "xgboost"))

    if family == "logistic_regression":
        params = {
            "max_iter": int(parsed.get("max_iter", 1000)),
            "class_weight": parsed.get("class_weight", "balanced"),
            "C": float(parsed.get("C", 1.0)),
            "random_state": int(parsed.get("random_state", RANDOM_STATE)),
        }
        return family, LogisticRegression(**params), params

    if family == "random_forest":
        params = {
            "n_estimators": int(parsed.get("n_estimators", 150)),
            "max_depth": parsed.get("max_depth", 14),
            "min_samples_leaf": int(parsed.get("min_samples_leaf", 5)),
            "class_weight": parsed.get("class_weight", "balanced"),
            "random_state": int(parsed.get("random_state", RANDOM_STATE)),
            "n_jobs": -1,
        }
        return family, RandomForestClassifier(**params), params

    params = {
        "n_estimators": int(parsed.get("n_estimators", 200)),
        "max_depth": int(parsed.get("max_depth", 6)),
        "learning_rate": float(parsed.get("learning_rate", 0.08)),
        "subsample": float(parsed.get("subsample", 0.85)),
        "colsample_bytree": float(parsed.get("colsample_bytree", 0.85)),
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "eval_metric": str(parsed.get("eval_metric", "logloss")),
        "random_state": int(parsed.get("random_state", RANDOM_STATE)),
        "n_jobs": -1,
    }
    return "xgboost", XGBClassifier(**params), params


def _get_mlflow_client(tracking_uri: str) -> Any:
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=tracking_uri)


def read_champion_hyperparams(
    client: Any,
    model_name: str = REGISTERED_MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
) -> tuple[str, str, dict[str, Any]]:
    """Load the champion version, run_id, and logged parameters from MLflow."""
    mv = client.get_model_version_by_alias(model_name, champion_alias)
    run = client.get_run(mv.run_id)
    return str(mv.version), str(mv.run_id), dict(run.data.params)


def train_challenger(
    recent_df: pd.DataFrame,
    old_train_df: pd.DataFrame,
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
    challenger_alias: str = CHALLENGER_ALIAS,
    experiment_name: str = RETRAIN_EXPERIMENT_NAME,
    holdout_frac: float = RETRAIN_HOLDOUT_FRAC,
    old_sample_size: int = RETRAIN_OLD_SAMPLE,
    recent_weight: float = RETRAIN_RECENT_WEIGHT,
    random_state: int = RANDOM_STATE,
    model_tags: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Train a challenger using champion hyperparameters, register, and alias @challenger."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    client = _get_mlflow_client(uri)

    champion_version, champion_run_id, champ_params = read_champion_hyperparams(
        client, model_name=model_name, champion_alias=champion_alias
    )
    champion_model = mlflow.sklearn.load_model(f"models:/{model_name}@{champion_alias}")

    train_combined, holdout_df, holdout_ids = build_training_set(
        recent_df=recent_df,
        old_train_df=old_train_df,
        holdout_frac=holdout_frac,
        old_sample_size=old_sample_size,
        recent_weight=recent_weight,
        random_state=random_state,
    )

    X_train = train_combined[FEATURE_COLUMNS]
    y_train = train_combined[TARGET_COLUMN]
    sample_weights = (
        train_combined["_sample_weight"].to_numpy(dtype=np.float64)
        if "_sample_weight" in train_combined.columns
        else None
    )
    X_holdout = holdout_df[FEATURE_COLUMNS]
    y_holdout = holdout_df[TARGET_COLUMN]

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    family, estimator, est_params = build_estimator_from_params(champ_params, scale_pos_weight)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )

    with mlflow.start_run(run_name=f"challenger_{family}") as run:
        if sample_weights is not None:
            pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weights)
        else:
            pipeline.fit(X_train, y_train)

        challenger_probs = pipeline.predict_proba(X_holdout)[:, 1]
        champion_probs = champion_model.predict_proba(X_holdout)[:, 1]

        challenger_metrics = compute_metrics(y_holdout, challenger_probs, prefix="holdout")
        champion_metrics = compute_metrics(y_holdout, champion_probs, prefix="champion_holdout")
        all_metrics = {**challenger_metrics, **champion_metrics}
        importances = extract_raw_feature_importances(pipeline)

        # Build the post-promotion monitoring reference from the newest shifted window (features only).
        ordered_recent = recent_df.copy()
        if "created_at" in ordered_recent.columns:
            ordered_recent = ordered_recent.sort_values("created_at", ascending=True)
        ref_features = ordered_recent[FEATURE_COLUMNS].tail(DRIFT_WINDOW_SIZE).copy()
        if ref_features.empty:
            ref_features = X_train.head(min(len(X_train), DRIFT_WINDOW_SIZE)).copy()
        ref_features[NUMERIC_FEATURES] = ref_features[NUMERIC_FEATURES].astype("float64")
        ref_pred_probs = pipeline.predict_proba(ref_features)[:, 1].astype("float64")

        mlflow.log_params(
            {
                "model_family": family,
                "parent_champion_version": champion_version,
                "parent_champion_run_id": champion_run_id,
                "recent_rows_total": len(recent_df),
                "holdout_rows": len(holdout_df),
                "train_combined_rows": len(train_combined),
                "recent_weight": recent_weight,
                "decision_threshold": PREDICTION_THRESHOLD,
                **est_params,
            }
        )
        mlflow.log_metrics(all_metrics)
        run_tags = {
            "phase": "phase_6_retrain",
            "role": "challenger",
            "parent_champion_version": champion_version,
        }
        if model_tags:
            for k, v in model_tags.items():
                run_tags[str(k)] = str(v)
        mlflow.set_tags(run_tags)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            holdout_file = tmp / "holdout_request_ids.json"
            holdout_file.write_text(json.dumps(holdout_ids, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(holdout_file), artifact_path="holdout")

            imp_file = tmp / "feature_importances.json"
            imp_file.write_text(json.dumps(importances, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(imp_file), artifact_path="feature_importances")

            feat_ref_file = tmp / "feature_reference.csv"
            ref_features.to_csv(feat_ref_file, index=False)
            mlflow.log_artifact(str(feat_ref_file), artifact_path="reference_data")

            pred_ref_file = tmp / "prediction_reference.csv"
            pd.DataFrame({"default_probability": ref_pred_probs}).to_csv(pred_ref_file, index=False)
            mlflow.log_artifact(str(pred_ref_file), artifact_path="reference_data")

        input_example = X_train.head(5)
        signature = infer_signature(input_example, pipeline.predict_proba(input_example))
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle",
            pip_requirements=["scikit-learn", "xgboost", "pandas", "numpy"],
            registered_model_name=model_name,
        )

    new_version = str(model_info.registered_model_version)
    if model_tags:
        for k, v in model_tags.items():
            client.set_model_version_tag(model_name, new_version, str(k), str(v))
    client.set_registered_model_alias(
        name=model_name,
        alias=challenger_alias,
        version=new_version,
    )

    return {
        "status": "challenger_registered",
        "champion_version": champion_version,
        "challenger_version": new_version,
        "challenger_run_id": run.info.run_id,
        "holdout_count": len(holdout_ids),
        "metrics": all_metrics,
    }


def fetch_recent_labelled_predictions(
    engine: Engine,
    max_rows: int = RETRAIN_RECENT_ROWS,
) -> pd.DataFrame:
    """Join `predictions` and `labels` to return up to the latest `max_rows` labelled rows."""
    db_feature_cols = [FEATURE_TO_DB_COLUMN[col] for col in FEATURE_COLUMNS]
    select_cols = [
        "p.request_id",
        "p.created_at",
        *[f"p.{col}" for col in db_feature_cols],
        "l.true_label",
    ]
    sql = text(
        f"""
        SELECT {", ".join(select_cols)}
        FROM predictions p
        INNER JOIN labels l ON l.request_id = p.request_id
        ORDER BY p.created_at DESC
        LIMIT :max_rows
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, {"max_rows": max_rows}).mappings().all()

    if not rows:
        return pd.DataFrame(columns=["request_id", "created_at", *FEATURE_COLUMNS, TARGET_COLUMN])

    df = pd.DataFrame([dict(r) for r in rows])
    df = df.sort_values(["created_at", "request_id"], ascending=True).reset_index(drop=True)
    df = df.rename(columns={**DB_COLUMN_TO_FEATURE, "true_label": TARGET_COLUMN})
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype("float64")
    return df


def count_requests_since_last_retrain(engine: Engine) -> Optional[int]:
    """Count predictions logged after the most recent completed retrain event."""
    with engine.connect() as conn:
        last_retrain_at = conn.execute(
            text(
                """
                SELECT MAX(created_at)
                FROM model_events
                WHERE event_type = 'challenger_registered'
                """
            )
        ).scalar_one()
        if last_retrain_at is None:
            return None
        return int(
            conn.execute(
                text("SELECT count(*) FROM predictions WHERE created_at > :since"),
                {"since": last_retrain_at},
            ).scalar_one()
        )


def log_model_event(
    engine: Engine,
    event_type: str,
    reason: Optional[str] = None,
    champion_version: Optional[str] = None,
    challenger_version: Optional[str] = None,
    metrics: Optional[dict[str, Any]] = None,
    alert_id: Optional[int] = None,
) -> int:
    """Insert an audit row into `model_events` and return its `event_id`."""
    sql = text(
        """
        INSERT INTO model_events (
            event_type,
            reason,
            champion_version,
            challenger_version,
            metrics,
            alert_id
        )
        VALUES (
            :event_type,
            :reason,
            :champion_version,
            :challenger_version,
            CAST(:metrics AS JSONB),
            :alert_id
        )
        RETURNING event_id
        """
    )
    with engine.begin() as conn:
        return int(
            conn.execute(
                sql,
                {
                    "event_type": event_type,
                    "reason": reason,
                    "champion_version": champion_version,
                    "challenger_version": challenger_version,
                    "metrics": json.dumps(metrics) if metrics is not None else None,
                    "alert_id": alert_id,
                },
            ).scalar_one()
        )


def retrain_from_db(
    engine: Engine,
    tracking_uri: Optional[str] = None,
    train_path: Path = TRAIN_SPLIT_PATH,
    alert_id: Optional[int] = None,
    min_labelled: int = RETRAIN_MIN_LABELLED,
    recent_rows: int = RETRAIN_RECENT_ROWS,
    old_sample_size: int = RETRAIN_OLD_SAMPLE,
    holdout_frac: float = RETRAIN_HOLDOUT_FRAC,
    cooldown_requests: int = RETRAIN_COOLDOWN_REQUESTS,
    recent_weight: float = RETRAIN_RECENT_WEIGHT,
    model_tags: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Run guarded automated retraining from Postgres labels + train.csv."""
    import mlflow

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    client = _get_mlflow_client(uri)
    champion_version = str(
        client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS).version
    )

    recent_df = fetch_recent_labelled_predictions(engine, max_rows=recent_rows)
    req_since = count_requests_since_last_retrain(engine)

    ok, reason = check_guards(
        n_labelled=len(recent_df),
        requests_since_last_retrain=req_since,
        min_labelled=min_labelled,
        cooldown_requests=cooldown_requests,
    )
    if not ok:
        log_model_event(
            engine=engine,
            event_type="retrain_skipped",
            reason=reason,
            champion_version=champion_version,
            alert_id=alert_id,
        )
        logger.info("Retrain skipped (%s)", reason)
        return {"status": "retrain_skipped", "reason": reason, "champion_version": champion_version}

    log_model_event(
        engine=engine,
        event_type="retrain_started",
        reason="drift_alert_triggered",
        champion_version=champion_version,
        alert_id=alert_id,
    )

    old_train_df = pd.read_csv(train_path, usecols=FEATURE_COLUMNS + [TARGET_COLUMN])
    old_train_df[NUMERIC_FEATURES] = old_train_df[NUMERIC_FEATURES].astype("float64")

    res = train_challenger(
        recent_df=recent_df,
        old_train_df=old_train_df,
        tracking_uri=uri,
        holdout_frac=holdout_frac,
        old_sample_size=old_sample_size,
        recent_weight=recent_weight,
        model_tags=model_tags,
    )
    log_model_event(
        engine=engine,
        event_type="challenger_registered",
        reason="retrain_completed",
        champion_version=res["champion_version"],
        challenger_version=res["challenger_version"],
        metrics=res["metrics"],
        alert_id=alert_id,
    )
    logger.info(
        "Registered challenger v%s (champion remains v%s)",
        res["challenger_version"],
        res["champion_version"],
    )
    return res

