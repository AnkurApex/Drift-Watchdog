"""Champion-vs-challenger paired-bootstrap promotion gate (Phase 7)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import f1_score, roc_auc_score
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import Engine

from db.logger import DB_COLUMN_TO_FEATURE, FEATURE_TO_DB_COLUMN, build_database_url
from training.config import (
    API_URL,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PREDICTION_THRESHOLD,
    PROMOTE_BOOTSTRAP_RESAMPLES,
    PROMOTE_MAX_AUC_DROP,
    PROMOTE_MAX_LATENCY_INCREASE,
    PROMOTE_MIN_F1_MARGIN,
    PROMOTE_MIN_HOLDOUT_POSITIVES,
    PROMOTE_MIN_HOLDOUT_ROWS,
    PROMOTE_MIN_LATENCY_DIFF_MS,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    TARGET_COLUMN,
)
from training.retrain import log_model_event
from training.rollback import admin_headers, reload_and_verify_api

logger = logging.getLogger("drift_watchdog.promote")


def paired_bootstrap_f1_diff(
    y_true: np.ndarray,
    champion_preds: np.ndarray,
    challenger_preds: np.ndarray,
    n_bootstrap: int = PROMOTE_BOOTSTRAP_RESAMPLES,
    seed: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    """Compute 95% paired-bootstrap CI for (challenger_F1 - champion_F1)."""
    y_arr = np.asarray(y_true, dtype=np.int8)
    champ_arr = np.asarray(champion_preds, dtype=np.int8)
    chal_arr = np.asarray(challenger_preds, dtype=np.int8)
    n = len(y_arr)
    if n == 0:
        raise ValueError("Holdout set is empty; cannot run paired bootstrap.")

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=np.float64)
    batch_size = min(250, max(1, n_bootstrap))

    def _batch_f1(y_b: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        tp = np.sum((y_b == 1) & (p_b == 1), axis=1, dtype=np.float64)
        fp = np.sum((y_b == 0) & (p_b == 1), axis=1, dtype=np.float64)
        fn = np.sum((y_b == 1) & (p_b == 0), axis=1, dtype=np.float64)
        denom = 2.0 * tp + fp + fn
        return np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)

    for start in range(0, n_bootstrap, batch_size):
        k = min(batch_size, n_bootstrap - start)
        idx = rng.integers(0, n, size=(k, n))
        yb = y_arr[idx]
        champ_f1_b = _batch_f1(yb, champ_arr[idx])
        chal_f1_b = _batch_f1(yb, chal_arr[idx])
        diffs[start : start + k] = chal_f1_b - champ_f1_b

    ci_low = float(np.percentile(diffs, 2.5))
    ci_high = float(np.percentile(diffs, 97.5))
    return ci_low, ci_high, float(np.mean(diffs))


def evaluate_promotion_gate(
    y_true: np.ndarray,
    champion_probs: np.ndarray,
    challenger_probs: np.ndarray,
    champion_latency_ms: float,
    challenger_latency_ms: float,
    min_f1_margin: float = PROMOTE_MIN_F1_MARGIN,
    max_auc_drop: float = PROMOTE_MAX_AUC_DROP,
    max_latency_increase: float = PROMOTE_MAX_LATENCY_INCREASE,
    min_latency_abs_ms: float = PROMOTE_MIN_LATENCY_DIFF_MS,
    min_holdout_rows: int = PROMOTE_MIN_HOLDOUT_ROWS,
    min_holdout_positives: int = PROMOTE_MIN_HOLDOUT_POSITIVES,
    n_bootstrap: int = PROMOTE_BOOTSTRAP_RESAMPLES,
    threshold: float = PREDICTION_THRESHOLD,
    bootstrap_seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run all promotion gate checks over paired predictions on the same holdout."""
    y_arr = np.asarray(y_true, dtype=int)
    n_rows = int(len(y_arr))
    n_positives = int(np.sum(y_arr == 1))

    if n_rows < min_holdout_rows or n_positives < min_holdout_positives:
        reason = (
            f"deferred_insufficient_holdout: rows={n_rows} (min={min_holdout_rows}), "
            f"positives={n_positives} (min={min_holdout_positives})"
        )
        return {
            "status": "deferred_insufficient_holdout",
            "approved": False,
            "deferred": True,
            "reason": reason,
            "checks": {
                "min_holdout_rows_ok": n_rows >= min_holdout_rows,
                "min_holdout_positives_ok": n_positives >= min_holdout_positives,
            },
            "holdout_rows": n_rows,
            "holdout_positives": n_positives,
        }

    champ_p = np.asarray(champion_probs, dtype=np.float64)
    chal_p = np.asarray(challenger_probs, dtype=np.float64)
    champ_bin = (champ_p >= threshold).astype(int)
    chal_bin = (chal_p >= threshold).astype(int)

    champion_f1 = float(f1_score(y_arr, champ_bin, zero_division=0))
    challenger_f1 = float(f1_score(y_arr, chal_bin, zero_division=0))
    f1_diff = challenger_f1 - champion_f1

    ci_low, ci_high, boot_mean = paired_bootstrap_f1_diff(
        y_arr,
        champ_bin,
        chal_bin,
        n_bootstrap=n_bootstrap,
        seed=bootstrap_seed,
    )

    if len(np.unique(y_arr)) >= 2:
        champion_auc = float(roc_auc_score(y_arr, champ_p))
        challenger_auc = float(roc_auc_score(y_arr, chal_p))
    else:
        champion_auc = 0.0
        challenger_auc = 0.0
    auc_diff = challenger_auc - champion_auc

    denom_lat = max(float(champion_latency_ms), 1e-6)
    latency_diff_ms = float(challenger_latency_ms) - float(champion_latency_ms)
    latency_increase_frac = latency_diff_ms / denom_lat
    latency_blocked = (latency_increase_frac > max_latency_increase) and (latency_diff_ms > min_latency_abs_ms)

    checks = {
        "f1_margin_ok": bool(f1_diff >= min_f1_margin),
        "bootstrap_ci_ok": bool(ci_low > 0.0),
        "auc_guard_ok": bool(auc_diff >= -max_auc_drop),
        "latency_guard_ok": bool(not latency_blocked),
    }
    approved = all(checks.values())

    failures: list[str] = []
    if not checks["f1_margin_ok"]:
        failures.append(f"f1_diff={f1_diff:+.4f} < margin={min_f1_margin:.4f}")
    if not checks["bootstrap_ci_ok"]:
        failures.append(f"ci_low={ci_low:+.4f} <= 0")
    if not checks["auc_guard_ok"]:
        failures.append(f"auc_diff={auc_diff:+.4f} < -{max_auc_drop:.4f}")
    if not checks["latency_guard_ok"]:
        failures.append(
            f"latency_increase={latency_increase_frac:+.2%} (+{latency_diff_ms:.2f}ms > +{max_latency_increase:.0%} & +{min_latency_abs_ms:.1f}ms)"
        )

    reason = (
        f"approved: f1_diff={f1_diff:+.4f}, ci=[{ci_low:+.4f}, {ci_high:+.4f}], "
        f"auc_diff={auc_diff:+.4f}, latency={latency_increase_frac:+.2%}"
        if approved
        else "rejected: " + "; ".join(failures)
    )

    return {
        "status": "approved" if approved else "rejected",
        "approved": approved,
        "deferred": False,
        "reason": reason,
        "checks": checks,
        "holdout_rows": n_rows,
        "holdout_positives": n_positives,
        "champion_f1": round(champion_f1, 6),
        "challenger_f1": round(challenger_f1, 6),
        "f1_diff": round(f1_diff, 6),
        "f1_diff_ci_low": round(ci_low, 6),
        "f1_diff_ci_high": round(ci_high, 6),
        "f1_diff_bootstrap_mean": round(boot_mean, 6),
        "champion_auc": round(champion_auc, 6),
        "challenger_auc": round(challenger_auc, 6),
        "auc_diff": round(auc_diff, 6),
        "champion_latency_ms": round(float(champion_latency_ms), 3),
        "challenger_latency_ms": round(float(challenger_latency_ms), 3),
        "latency_diff_ms": round(latency_diff_ms, 3),
        "latency_increase_frac": round(float(latency_increase_frac), 6),
    }


def fetch_holdout_dataset(engine: Engine, holdout_request_ids: list[str]) -> pd.DataFrame:
    """Load exact holdout features and ground-truth labels from `predictions` JOIN `labels`."""
    if not holdout_request_ids:
        raise ValueError("holdout_request_ids list is empty.")

    db_cols = [FEATURE_TO_DB_COLUMN[col] for col in FEATURE_COLUMNS]
    select_cols = ["p.request_id", "p.created_at", *[f"p.{c}" for c in db_cols], "l.true_label"]
    sql = text(
        f"""
        SELECT {", ".join(select_cols)}
        FROM predictions p
        INNER JOIN labels l ON l.request_id = p.request_id
        WHERE p.request_id IN :req_ids
        ORDER BY p.created_at ASC, p.request_id ASC
        """
    ).bindparams(bindparam("req_ids", expanding=True))

    with engine.connect() as conn:
        rows = conn.execute(sql, {"req_ids": [str(r) for r in holdout_request_ids]}).mappings().all()

    if not rows:
        raise RuntimeError("No matching labelled rows found in Postgres for holdout_request_ids.")

    df = pd.DataFrame([dict(r) for r in rows])
    df = df.rename(columns={**DB_COLUMN_TO_FEATURE, "true_label": TARGET_COLUMN})
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype("float64")
    return df


def _set_classifier_n_jobs(model: Any, n_jobs: Optional[int]) -> Optional[int]:
    """Temporarily set classifier `n_jobs` when supported and return previous value."""
    clf = None
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        clf = model.named_steps["classifier"]
    elif hasattr(model, "n_jobs"):
        clf = model
    if clf is None or not hasattr(clf, "n_jobs"):
        return None
    prev = getattr(clf, "n_jobs", None)
    if n_jobs is not None:
        clf.set_params(n_jobs=n_jobs)
    return prev


def score_models_on_holdout(
    champion_model: Any,
    challenger_model: Any,
    X_holdout: pd.DataFrame,
    n_repeats: int = 15,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Score both models fresh on `X_holdout` with interleaved order to avoid cache/thermal bias."""
    prev_champ_jobs = _set_classifier_n_jobs(champion_model, 1)
    prev_chal_jobs = _set_classifier_n_jobs(challenger_model, 1)
    try:
        if not X_holdout.empty:
            _ = champion_model.predict_proba(X_holdout)
            _ = challenger_model.predict_proba(X_holdout)

        champ_times: list[float] = []
        chal_times: list[float] = []
        champ_probs = np.empty(len(X_holdout), dtype=np.float64)
        chal_probs = np.empty(len(X_holdout), dtype=np.float64)

        for idx in range(max(1, n_repeats)):
            if idx % 2 == 0:
                t0 = time.perf_counter()
                champ_probs = np.asarray(champion_model.predict_proba(X_holdout)[:, 1], dtype=np.float64)
                champ_times.append((time.perf_counter() - t0) * 1000.0)

                t1 = time.perf_counter()
                chal_probs = np.asarray(challenger_model.predict_proba(X_holdout)[:, 1], dtype=np.float64)
                chal_times.append((time.perf_counter() - t1) * 1000.0)
            else:
                t1 = time.perf_counter()
                chal_probs = np.asarray(challenger_model.predict_proba(X_holdout)[:, 1], dtype=np.float64)
                chal_times.append((time.perf_counter() - t1) * 1000.0)

                t0 = time.perf_counter()
                champ_probs = np.asarray(champion_model.predict_proba(X_holdout)[:, 1], dtype=np.float64)
                champ_times.append((time.perf_counter() - t0) * 1000.0)

        return champ_probs, chal_probs, float(np.median(champ_times)), float(np.median(chal_times))
    finally:
        if prev_champ_jobs is not None:
            _set_classifier_n_jobs(champion_model, prev_champ_jobs)
        if prev_chal_jobs is not None:
            _set_classifier_n_jobs(challenger_model, prev_chal_jobs)


def _clear_challenger_alias(client: Any, model_name: str, alias: str) -> None:
    try:
        client.delete_registered_model_alias(model_name, alias)
    except Exception:
        pass


def evaluate_and_promote(
    engine: Engine,
    tracking_uri: Optional[str] = None,
    model_name: str = REGISTERED_MODEL_NAME,
    champion_alias: str = CHAMPION_ALIAS,
    challenger_alias: str = CHALLENGER_ALIAS,
    challenger_version: Optional[str] = None,
    api_url: str = API_URL,
    alert_id: Optional[int] = None,
    dry_run: bool = False,
    min_f1_margin: float = PROMOTE_MIN_F1_MARGIN,
    max_auc_drop: float = PROMOTE_MAX_AUC_DROP,
    max_latency_increase: float = PROMOTE_MAX_LATENCY_INCREASE,
    min_latency_abs_ms: float = PROMOTE_MIN_LATENCY_DIFF_MS,
    min_holdout_rows: int = PROMOTE_MIN_HOLDOUT_ROWS,
    min_holdout_positives: int = PROMOTE_MIN_HOLDOUT_POSITIVES,
    n_bootstrap: int = PROMOTE_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compare @champion vs @challenger on MLflow holdout and promote, reject, or rollback."""
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)

    champ_mv = client.get_model_version_by_alias(model_name, champion_alias)
    champ_ver = str(champ_mv.version)

    if challenger_version is not None:
        chal_mv = client.get_model_version(model_name, str(challenger_version))
    else:
        try:
            chal_mv = client.get_model_version_by_alias(model_name, challenger_alias)
        except MlflowException:
            return {"status": "no_challenger", "champion_version": champ_ver}
    chal_ver = str(chal_mv.version)

    holdout_path = client.download_artifacts(chal_mv.run_id, "holdout/holdout_request_ids.json")
    holdout_ids = json.loads(Path(holdout_path).read_text(encoding="utf-8"))

    holdout_df = fetch_holdout_dataset(engine, holdout_ids)
    X_holdout = holdout_df[FEATURE_COLUMNS]
    y_holdout = holdout_df[TARGET_COLUMN].to_numpy(dtype=int)

    champ_model = mlflow.sklearn.load_model(f"models:/{model_name}/{champ_ver}")
    chal_model = mlflow.sklearn.load_model(f"models:/{model_name}/{chal_ver}")

    champ_probs, chal_probs, champ_lat_ms, chal_lat_ms = score_models_on_holdout(
        champ_model, chal_model, X_holdout
    )

    decision = evaluate_promotion_gate(
        y_true=y_holdout,
        champion_probs=champ_probs,
        challenger_probs=chal_probs,
        champion_latency_ms=champ_lat_ms,
        challenger_latency_ms=chal_lat_ms,
        min_f1_margin=min_f1_margin,
        max_auc_drop=max_auc_drop,
        max_latency_increase=max_latency_increase,
        min_latency_abs_ms=min_latency_abs_ms,
        min_holdout_rows=min_holdout_rows,
        min_holdout_positives=min_holdout_positives,
        n_bootstrap=n_bootstrap,
        bootstrap_seed=bootstrap_seed,
    )

    base_payload = {
        "champion_version": champ_ver,
        "challenger_version": chal_ver,
        "holdout_count": len(holdout_df),
        **decision,
    }

    if decision.get("deferred"):
        if dry_run:
            return {**base_payload, "status": "deferred_insufficient_holdout", "dry_run": True}
        client.set_model_version_tag(model_name, chal_ver, "gate_decision", "deferred_insufficient_holdout")
        client.set_model_version_tag(model_name, chal_ver, "gate_reason", decision["reason"][:250])
        log_model_event(
            engine=engine,
            event_type="deferred_insufficient_holdout",
            reason=decision["reason"],
            champion_version=champ_ver,
            challenger_version=chal_ver,
            metrics=base_payload,
            alert_id=alert_id,
        )
        logger.info("Deferred challenger v%s: %s", chal_ver, decision["reason"])
        return {**base_payload, "status": "deferred_insufficient_holdout"}

    if dry_run:
        status_label = "dry_run_promoted" if decision["approved"] else "dry_run_rejected"
        return {**base_payload, "status": status_label}

    # Tag challenger with evaluation summary regardless of pass/fail.
    client.set_model_version_tag(model_name, chal_ver, "gate_f1_diff", str(decision["f1_diff"]))
    client.set_model_version_tag(
        model_name, chal_ver, "gate_ci_95", f"[{decision['f1_diff_ci_low']}, {decision['f1_diff_ci_high']}]"
    )
    client.set_model_version_tag(model_name, chal_ver, "gate_auc_diff", str(decision["auc_diff"]))

    if not decision["approved"]:
        client.set_model_version_tag(model_name, chal_ver, "gate_decision", "rejected")
        client.set_model_version_tag(model_name, chal_ver, "gate_reason", decision["reason"][:250])
        _clear_challenger_alias(client, model_name, challenger_alias)
        log_model_event(
            engine=engine,
            event_type="rejected",
            reason=decision["reason"],
            champion_version=champ_ver,
            challenger_version=chal_ver,
            metrics=base_payload,
            alert_id=alert_id,
        )
        logger.info("Rejected challenger v%s vs champion v%s: %s", chal_ver, champ_ver, decision["reason"])
        return {**base_payload, "status": "rejected"}

    # Promotion order (safe against API failure):
    # 1. Tag previous_champion_version on new version
    # 2. Point @champion -> challenger
    # 3. Call POST /reload and verify GET /health reports challenger
    # 4. On failure, auto-revert @champion -> old version & log rolled_back
    client.set_model_version_tag(model_name, chal_ver, "previous_champion_version", champ_ver)
    client.set_model_version_tag(model_name, chal_ver, "gate_decision", "promoted")
    client.set_registered_model_alias(name=model_name, alias=champion_alias, version=chal_ver)

    reload_ok, reload_detail = reload_and_verify_api(chal_ver, api_url=api_url)
    if not reload_ok:
        client.set_registered_model_alias(name=model_name, alias=champion_alias, version=champ_ver)
        try:
            requests.post(
                f"{api_url.rstrip('/')}/reload",
                headers=admin_headers(),
                timeout=10.0,
            )
        except Exception:
            pass
        client.set_model_version_tag(model_name, chal_ver, "gate_decision", "rolled_back")
        client.set_model_version_tag(model_name, chal_ver, "rollback_reason", reload_detail[:250])
        rb_reason = f"reload_verification_failed: {reload_detail}"
        log_model_event(
            engine=engine,
            event_type="rolled_back",
            reason=rb_reason,
            champion_version=champ_ver,
            challenger_version=chal_ver,
            metrics={**base_payload, "from_version": chal_ver, "to_version": champ_ver},
            alert_id=alert_id,
        )
        logger.error("Promotion v%s -> v%s failed reload check; rolled back: %s", champ_ver, chal_ver, rb_reason)
        return {**base_payload, "status": "rolled_back", "rollback_reason": rb_reason}

    _clear_challenger_alias(client, model_name, challenger_alias)
    promo_metrics = {
        **base_payload,
        "previous_champion_version": champ_ver,
        "holdout_f1": decision["challenger_f1"],
        "holdout_roc_auc": decision["challenger_auc"],
    }
    log_model_event(
        engine=engine,
        event_type="promoted",
        reason=decision["reason"],
        champion_version=chal_ver,
        challenger_version=chal_ver,
        metrics=promo_metrics,
        alert_id=alert_id,
    )
    logger.info("Promoted v%s -> v%s (%s)", champ_ver, chal_ver, decision["reason"])
    return {**base_payload, "status": "promoted", "new_champion_version": chal_ver}


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Evaluate @challenger vs @champion and promote or reject.")
    parser.add_argument("--challenger-version", default=None, help="Evaluate a specific version instead of @challenger.")
    parser.add_argument("--api-url", default=os.getenv("API_URL", API_URL))
    parser.add_argument("--dry-run", action="store_true", help="Print decision without modifying MLflow/API/DB.")
    parser.add_argument("--min-f1-margin", type=float, default=PROMOTE_MIN_F1_MARGIN)
    parser.add_argument("--max-auc-drop", type=float, default=PROMOTE_MAX_AUC_DROP)
    parser.add_argument("--max-latency-increase", type=float, default=PROMOTE_MAX_LATENCY_INCREASE)
    parser.add_argument("--n-bootstrap", type=int, default=PROMOTE_BOOTSTRAP_RESAMPLES)
    args = parser.parse_args()

    db_url = build_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL / POSTGRES_* env vars must be configured.")
    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        res = evaluate_and_promote(
            engine=engine,
            challenger_version=args.challenger_version,
            api_url=args.api_url,
            dry_run=args.dry_run,
            min_f1_margin=args.min_f1_margin,
            max_auc_drop=args.max_auc_drop,
            max_latency_increase=args.max_latency_increase,
            n_bootstrap=args.n_bootstrap,
        )
        print(json.dumps(res, indent=2))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()

