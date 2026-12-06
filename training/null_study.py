"""Reproducible null study: N retrain-and-gate cycles on stable data with `--dry-run` gate."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from training.config import (
    ARTIFACTS_DIR,
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    ID_COLUMN,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PROMOTE_BOOTSTRAP_RESAMPLES,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    RETRAIN_RECENT_ROWS,
    STREAM_SPLIT_PATH,
    TARGET_COLUMN,
    TRAIN_SPLIT_PATH,
)
from training.promote import evaluate_and_promote
from training.retrain import train_challenger


def run_null_study(
    cycles: int = 30,
    recent_rows: int = RETRAIN_RECENT_ROWS,
    base_seed: int = 2000,
    scenario: str = "stable",
    pre_stable_rows: int = 1000,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Run `cycles` retrain + `evaluate_and_promote(..., dry_run=True)` cycles."""
    if out_json is None:
        fname = "power_study_results.json" if scenario == "multi" else "null_study_results.json"
        out_json = ARTIFACTS_DIR / fname
    source_uri = os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    src_client = MlflowClient(tracking_uri=source_uri)
    champ_mv = src_client.get_model_version_by_alias(REGISTERED_MODEL_NAME, CHAMPION_ALIAS)
    champ_run = src_client.get_run(champ_mv.run_id)
    champ_params = dict(champ_run.data.params)
    champ_model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}@{CHAMPION_ALIAS}")

    old_df = pd.read_csv(TRAIN_SPLIT_PATH, usecols=FEATURE_COLUMNS + [TARGET_COLUMN])
    stream_df = pd.read_csv(
        STREAM_SPLIT_PATH,
        usecols=[ID_COLUMN, "stream_request_idx"] + FEATURE_COLUMNS + [TARGET_COLUMN],
    )
    old_df[NUMERIC_FEATURES] = old_df[NUMERIC_FEATURES].astype("float64")
    stream_df[NUMERIC_FEATURES] = stream_df[NUMERIC_FEATURES].astype("float64")

    cycle_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp = Path(tmp_dir)
        db_uri = f"sqlite:///{(tmp / 'null_study_mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(db_uri)
        local_client = MlflowClient(tracking_uri=db_uri)
        art_uri = (tmp / "mlartifacts").as_uri()
        local_client.create_experiment("null-study-champ", artifact_location=art_uri)
        local_client.create_experiment("null-study-chal", artifact_location=art_uri)
        mlflow.set_experiment("null-study-champ")

        x_ex = old_df[FEATURE_COLUMNS].head(5)
        sig = infer_signature(x_ex, champ_model.predict_proba(x_ex))
        with mlflow.start_run(run_name="champ_v3_clone"):
            mlflow.log_params(champ_params)
            info = mlflow.sklearn.log_model(
                sk_model=champ_model,
                name="model",
                signature=sig,
                serialization_format="cloudpickle",
                pip_requirements=["scikit-learn", "xgboost", "pandas", "numpy"],
                registered_model_name=REGISTERED_MODEL_NAME,
            )
        local_client.set_registered_model_alias(
            REGISTERED_MODEL_NAME, CHAMPION_ALIAS, str(info.registered_model_version)
        )

        for idx in range(cycles):
            seed = base_seed + idx
            sample_df = stream_df.sample(n=recent_rows, random_state=seed).reset_index(drop=True)
            if scenario == "multi":
                shift_start = min(max(0, pre_stable_rows), len(sample_df))
                sample_df.loc[shift_start:, "income"] = sample_df.loc[shift_start:, "income"] * 1.8
                sample_df.loc[shift_start:, "loan_amount"] = sample_df.loc[shift_start:, "loan_amount"] * 1.6
                sample_df.loc[shift_start:, "LTV"] = sample_df.loc[shift_start:, "LTV"] * 1.4
            elif scenario != "stable":
                raise ValueError(f"Unsupported scenario: {scenario}")

            sample_df["request_id"] = [
                f"{scenario}-c{idx}-loan-{int(r[ID_COLUMN])}-idx-{int(r['stream_request_idx'])}"
                for _, r in sample_df.iterrows()
            ]
            sample_df["created_at"] = pd.date_range("2026-12-06T00:00:00Z", periods=len(sample_df), freq="s")

            retrain_res = train_challenger(
                recent_df=sample_df,
                old_train_df=old_df,
                tracking_uri=db_uri,
                experiment_name="null-study-chal",
                random_state=seed,
            )

            holdout_art = local_client.download_artifacts(
                retrain_res["challenger_run_id"], "holdout/holdout_request_ids.json"
            )
            hold_ids = set(json.loads(Path(holdout_art).read_text(encoding="utf-8")))
            holdout_df = sample_df.loc[sample_df["request_id"].isin(hold_ids)].reset_index(drop=True)

            with patch("training.promote.fetch_holdout_dataset", return_value=holdout_df):
                gate_res = evaluate_and_promote(
                    engine=MagicMock(),
                    tracking_uri=db_uri,
                    challenger_version=retrain_res["challenger_version"],
                    dry_run=True,
                    n_bootstrap=PROMOTE_BOOTSTRAP_RESAMPLES,
                    bootstrap_seed=RANDOM_STATE,
                )

            cycle_rows.append(
                {
                    "cycle": idx + 1,
                    "seed": seed,
                    "status": gate_res["status"],
                    "approved": bool(gate_res.get("approved", False)),
                    "holdout_rows": gate_res.get("holdout_rows"),
                    "f1_diff": gate_res.get("f1_diff"),
                    "ci_low": gate_res.get("f1_diff_ci_low"),
                    "ci_high": gate_res.get("f1_diff_ci_high"),
                    "auc_diff": gate_res.get("auc_diff"),
                    "reason": gate_res.get("reason"),
                }
            )
            print(
                f"[{idx+1:02d}/{cycles}] seed={seed} status={gate_res['status']} "
                f"f1_diff={gate_res.get('f1_diff')} ci=[{gate_res.get('f1_diff_ci_low')}, {gate_res.get('f1_diff_ci_high')}]",
                flush=True,
            )

    approved_count = sum(1 for r in cycle_rows if r["approved"])
    f1_diffs = [float(r["f1_diff"]) for r in cycle_rows if r["f1_diff"] is not None]
    rate_key = "promotion_rate" if scenario != "stable" else "false_promotion_rate"
    count_key = "promotions" if scenario != "stable" else "false_promotions"
    summary = {
        "scenario": scenario,
        "cycles": cycles,
        "recent_rows": recent_rows,
        "pre_stable_rows": pre_stable_rows if scenario == "multi" else 0,
        count_key: approved_count,
        rate_key: round(approved_count / max(cycles, 1), 4),
        "mean_f1_diff": round(float(np.mean(f1_diffs)), 6) if f1_diffs else None,
        "min_f1_diff": round(float(np.min(f1_diffs)), 6) if f1_diffs else None,
        "max_f1_diff": round(float(np.max(f1_diffs)), 6) if f1_diffs else None,
        "results": cycle_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run N null or power-study retrain + dry-run gate cycles.")
    parser.add_argument("--cycles", type=int, default=30)
    parser.add_argument("--recent-rows", type=int, default=RETRAIN_RECENT_ROWS)
    parser.add_argument("--base-seed", type=int, default=2000)
    parser.add_argument("--scenario", choices=["stable", "multi"], default="stable")
    parser.add_argument("--pre-stable-rows", type=int, default=1000)
    args = parser.parse_args()
    summary = run_null_study(
        cycles=args.cycles,
        recent_rows=args.recent_rows,
        base_seed=args.base_seed,
        scenario=args.scenario,
        pre_stable_rows=args.pre_stable_rows,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
