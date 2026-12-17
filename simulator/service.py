"""FastAPI simulator service for fast live drift demos and deterministic resets."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from db.logger import build_database_url
from monitor.drift_job import _execute_retrain_and_gate, ensure_drift_tables, run_drift_check
from simulator.release_labels import release_delayed_labels
from simulator.transforms import SCENARIO_PRESETS, build_scenario_rows
from training.bootstrap import resolve_baseline_version
from training.config import (
    API_URL,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    DEFAULT_LABEL_DELAY_REQUESTS,
    ID_COLUMN,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    RETRAIN_MIN_LABELLED,
    SIMULATE_ADVISORY_LOCK_KEY,
    SIMULATE_COOLDOWN_SECONDS,
    SIMULATION_SOURCE_VALUE,
    SOURCE_TAG_KEY,
    STREAM_SPLIT_PATH,
    TARGET_COLUMN,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)
from training.rollback import reload_and_verify_api

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("drift_watchdog.simulator")

app = FastAPI(title="Drift Watchdog Simulator", version="1.0.0")

_STATE_LOCK = Lock()
_CANCEL_EVENT = Event()
_WORKER_THREAD: Optional[Thread] = None
_STREAM_CACHE: Optional[pd.DataFrame] = None

_SIM_STATE: dict[str, Any] = {
    "running": False,
    "scenario": None,
    "shift_mode": None,
    "stage": "idle",
    "progress_rows": 0,
    "total_rows": 0,
    "labels_released": 0,
    "drift_detected": False,
    "perf_degraded": False,
    "alert_fired": False,
    "alert_id": None,
    "retrain_attempts": 0,
    "decision": None,
    "decision_metrics": None,
    "started_at": None,
    "finished_at": None,
    "elapsed_s": None,
    "error": None,
}


class SimulateRequest(BaseModel):
    scenario: str = Field(..., description="One of: harmful, harmless, concept")
    shift_mode: str = Field(default="sudden", description="One of: sudden, gradual")
    total_rows: Optional[int] = Field(default=None, ge=500, le=20000)
    seed: Optional[int] = Field(default=None)


def is_demo_mode() -> bool:
    """Return True when interactive demo endpoints are enabled."""
    return os.getenv("DEMO_MODE", "false").lower() in {"1", "true", "yes"}


def _get_cooldown_seconds() -> float:
    return float(os.getenv("SIMULATE_COOLDOWN_SECONDS", str(SIMULATE_COOLDOWN_SECONDS)))


def _require_demo_mode() -> None:
    if not is_demo_mode():
        raise HTTPException(
            status_code=403,
            detail="Simulation and reset endpoints are disabled when DEMO_MODE=false.",
        )


def _get_stream_pool(stream_path: Path = STREAM_SPLIT_PATH) -> pd.DataFrame:
    global _STREAM_CACHE
    if _STREAM_CACHE is None or stream_path != STREAM_SPLIT_PATH:
        if not stream_path.exists():
            raise FileNotFoundError(f"Stream pool not found at {stream_path}")
        df = pd.read_csv(stream_path)
        if stream_path == STREAM_SPLIT_PATH:
            _STREAM_CACHE = df
        return df
    return _STREAM_CACHE


def _update_state(**updates: Any) -> None:
    with _STATE_LOCK:
        _SIM_STATE.update(updates)


def _status_snapshot() -> dict[str, Any]:
    with _STATE_LOCK:
        snap = dict(_SIM_STATE)
        finished_at = snap.pop("finished_at", None)
        started_at = snap.pop("started_at", None)
        cooldown = _get_cooldown_seconds()
        cooldown_remaining = 0.0
        if not snap["running"] and finished_at is not None and cooldown > 0:
            cooldown_remaining = max(0.0, cooldown - (time.monotonic() - finished_at))
        if snap["running"] and started_at is not None:
            snap["elapsed_s"] = round(time.monotonic() - started_at, 2)
        snap["demo_mode"] = is_demo_mode()
        snap["cooldown_remaining_s"] = round(cooldown_remaining, 2)
        return snap


async def _send_block_async(
    client: httpx.AsyncClient,
    predict_url: str,
    payloads: list[dict[str, Any]],
    workers: int = 16,
) -> tuple[int, int]:
    batch_url = f"{predict_url}_batch"
    chunk_size = 100
    chunks = [payloads[i : i + chunk_size] for i in range(0, len(payloads), chunk_size)]
    sem = asyncio.Semaphore(workers)

    async def _post_chunk(chunk: list[dict[str, Any]]) -> tuple[int, int, bool]:
        async with sem:
            resp = await client.post(batch_url, json=chunk)
            if resp.status_code == 200:
                return len(chunk), 0, False
            if resp.status_code == 404:
                return 0, 0, True
            return 0, len(chunk), False

    results = await asyncio.gather(*[_post_chunk(c) for c in chunks], return_exceptions=True)
    if any((not isinstance(r, BaseException)) and r[2] for r in results):
        ok_count = 0
        err_count = 0

        async def _post_one(payload: dict[str, Any]) -> bool:
            async with sem:
                resp = await client.post(predict_url, json=payload)
                return resp.status_code == 200

        for res in await asyncio.gather(*[_post_one(p) for p in payloads], return_exceptions=True):
            if res is True:
                ok_count += 1
            else:
                err_count += 1
        return ok_count, err_count

    ok_count = sum(r[0] for r in results if not isinstance(r, BaseException))
    err_count = sum(r[1] if not isinstance(r, BaseException) else len(chunks[idx]) for idx, r in enumerate(results))
    return ok_count, err_count


def _wait_for_prediction_rows(engine: Engine, expected_min: int, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with engine.connect() as conn:
            count = int(conn.execute(text("SELECT count(*) FROM predictions")).scalar_one())
        if count >= expected_min:
            return
        time.sleep(0.05)


def _count_labels(engine: Engine) -> int:
    with engine.connect() as conn:
        return int(conn.execute(text("SELECT count(*) FROM labels")).scalar_one())


def _extract_decision(retrain_res: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    promo = retrain_res.get("promotion_result") or {}
    decision = str(promo.get("status") or retrain_res.get("status") or "none")
    metrics = {
        "champion_version": promo.get("champion_version") or retrain_res.get("champion_version"),
        "challenger_version": promo.get("challenger_version") or retrain_res.get("challenger_version"),
        "f1_diff": promo.get("f1_diff"),
        "ci_low": promo.get("f1_diff_ci_low"),
        "ci_high": promo.get("f1_diff_ci_high"),
        "auc_diff": promo.get("auc_diff"),
        "holdout_rows": promo.get("holdout_rows") or promo.get("holdout_count"),
        "reason": promo.get("reason") or retrain_res.get("reason"),
    }
    return decision, metrics


def _run_simulation_worker(
    scenario: str,
    shift_mode: str,
    total_rows: Optional[int],
    seed: Optional[int],
    database_url: Optional[str] = None,
    api_url: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    reports_dir: Optional[Path] = None,
    stream_path: Path = STREAM_SPLIT_PATH,
    train_path: Path = TRAIN_SPLIT_PATH,
    val_path: Path = VAL_SPLIT_PATH,
    block_size: int = 500,
    workers: int = 24,
) -> None:
    spec = SCENARIO_PRESETS[scenario]
    n_rows = int(total_rows or spec.default_total_rows)
    db_url = database_url or build_database_url()
    if not db_url:
        _update_state(running=False, stage="failed", error="DATABASE_URL not configured", finished_at=time.monotonic())
        return
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    target_api = (api_url or os.getenv("API_URL", API_URL)).rstrip("/")
    predict_url = f"{target_api}/predict"
    mlflow_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    rep_dir = reports_dir or Path(os.getenv("DRIFT_REPORTS_DIR", str(REPORTS_DIR)))

    engine = create_engine(db_url, pool_pre_ping=True)
    lock_conn = None
    t_start = time.monotonic()

    try:
        if engine.dialect.name == "postgresql":
            ensure_drift_tables(engine)
            lock_conn = engine.connect()
            lock_conn.execute(
                text("SELECT pg_advisory_lock(:key)"),
                {"key": SIMULATE_ADVISORY_LOCK_KEY},
            )

        pool_df = _get_stream_pool(stream_path)
        label_by_loan_id = dict(
            zip(pool_df[ID_COLUMN].astype(int), pool_df[TARGET_COLUMN].astype(int))
        )
        prefix = f"sim-{int(time.time())}"
        payloads, label_overrides = build_scenario_rows(
            pool_df=pool_df,
            spec=spec,
            total_rows=n_rows,
            shift_mode=shift_mode,
            request_id_prefix=prefix,
            seed=seed,
        )

        with engine.connect() as conn:
            starting_preds = int(conn.execute(text("SELECT count(*) FROM predictions")).scalar_one())

        active_alert_id: Optional[int] = None
        retrain_attempts = 0
        latest_decision: Optional[str] = None
        latest_metrics: Optional[dict[str, Any]] = None
        sent_so_far = 0

        async def _stream_all_blocks() -> None:
            nonlocal active_alert_id, retrain_attempts, latest_decision, latest_metrics, sent_so_far
            limits = httpx.Limits(max_connections=max(workers * 2, 16), max_keepalive_connections=workers)
            async with httpx.AsyncClient(timeout=15.0, limits=limits) as client:
                for start in range(0, len(payloads), block_size):
                    if _CANCEL_EVENT.is_set():
                        _update_state(stage="cancelled", error="Cancelled by reset")
                        return

                    block = payloads[start : start + block_size]
                    ok_cnt, err_cnt = await _send_block_async(client, predict_url, block, workers=workers)
                    sent_so_far += ok_cnt
                    if ok_cnt == 0 and err_cnt > 0:
                        raise RuntimeError(f"All {err_cnt} /predict requests failed in block starting at {start}.")

                    _wait_for_prediction_rows(engine, starting_preds + sent_so_far, timeout_s=3.0)
                    release_delayed_labels(
                        engine=engine,
                        stream_path=stream_path,
                        delay_requests=DEFAULT_LABEL_DELAY_REQUESTS,
                        label_by_loan_id=label_by_loan_id,
                        request_label_overrides=label_overrides,
                    )
                    labelled_total = _count_labels(engine)

                    _update_state(
                        progress_rows=sent_so_far,
                        labels_released=labelled_total,
                    )

                    if _CANCEL_EVENT.is_set():
                        _update_state(stage="cancelled", error="Cancelled by reset")
                        return

                    drift_res = run_drift_check(
                        database_url=db_url,
                        window_size=block_size,
                        min_rows=block_size,
                        reports_dir=rep_dir,
                        train_path=train_path,
                        val_path=val_path,
                        tracking_uri=mlflow_uri,
                        trigger_retrain=False,
                        auto_promote=False,
                        api_url=target_api,
                        disable_telegram=True,
                        acquire_advisory_lock=False,
                        reference_sample_size=2000,
                    )

                    if drift_res.get("status") == "completed":
                        alert_fired_now = bool(drift_res.get("alert_fired"))
                        if alert_fired_now and drift_res.get("alert_id") is not None:
                            active_alert_id = int(drift_res["alert_id"])
                        drift_hit = bool(drift_res.get("rule_triggered") or drift_res.get("single_window_triggered"))
                        perf_hit = bool(drift_res.get("perf_degraded"))

                        with _STATE_LOCK:
                            if drift_hit:
                                _SIM_STATE["drift_detected"] = True
                            if perf_hit:
                                _SIM_STATE["perf_degraded"] = True
                            if alert_fired_now or active_alert_id is not None:
                                _SIM_STATE["alert_fired"] = True
                                _SIM_STATE["alert_id"] = active_alert_id
                                if _SIM_STATE["stage"] == "replaying" and retrain_attempts == 0:
                                    _SIM_STATE["stage"] = "drift_detected"

                    if (
                        active_alert_id is not None
                        and retrain_attempts == 0
                        and labelled_total >= RETRAIN_MIN_LABELLED
                    ):
                        _update_state(stage="retraining")
                        retrain_res = _execute_retrain_and_gate(
                            engine=engine,
                            tracking_uri=mlflow_uri,
                            train_path=train_path,
                            alert_id=active_alert_id,
                            api_url=target_api,
                            auto_promote=True,
                            model_tags={SOURCE_TAG_KEY: SIMULATION_SOURCE_VALUE},
                        )
                        retrain_attempts += 1
                        latest_decision, latest_metrics = _extract_decision(retrain_res)
                        _update_state(
                            retrain_attempts=retrain_attempts,
                            decision=latest_decision,
                            decision_metrics=latest_metrics,
                            stage="replaying",
                        )

        asyncio.run(_stream_all_blocks())

        if _CANCEL_EVENT.is_set():
            return

        # Staged retry at >= 4,500 labels if first attempt did not promote
        final_labels = _count_labels(engine)
        if (
            scenario == "harmful"
            and active_alert_id is not None
            and retrain_attempts == 1
            and latest_decision != "promoted"
            and final_labels >= 4500
        ):
            _update_state(stage="retraining")
            retry_res = _execute_retrain_and_gate(
                engine=engine,
                tracking_uri=mlflow_uri,
                train_path=train_path,
                alert_id=active_alert_id,
                api_url=target_api,
                auto_promote=True,
                cooldown_requests=0,
                model_tags={SOURCE_TAG_KEY: SIMULATION_SOURCE_VALUE},
            )
            retrain_attempts += 1
            latest_decision, latest_metrics = _extract_decision(retry_res)

        _update_state(
            running=False,
            stage="completed",
            progress_rows=sent_so_far,
            labels_released=final_labels,
            retrain_attempts=retrain_attempts,
            decision=latest_decision or "none",
            decision_metrics=latest_metrics,
            finished_at=time.monotonic(),
            elapsed_s=round(time.monotonic() - t_start, 2),
        )
    except Exception as exc:
        logger.exception("Simulation failed: %s", exc)
        _update_state(
            running=False,
            stage="failed",
            error=str(exc),
            finished_at=time.monotonic(),
            elapsed_s=round(time.monotonic() - t_start, 2),
        )
    finally:
        if lock_conn is not None:
            try:
                lock_conn.execute(
                    text("SELECT pg_advisory_unlock(:key)"),
                    {"key": SIMULATE_ADVISORY_LOCK_KEY},
                )
            except Exception:
                pass
            lock_conn.close()
        engine.dispose()


def reset_system_state(
    database_url: Optional[str] = None,
    tracking_uri: Optional[str] = None,
    api_url: Optional[str] = None,
    reports_dir: Optional[Path] = None,
    baseline_version: Optional[str] = None,
) -> dict[str, Any]:
    """Truncate operational tables, restore @champion to baseline, delete simulation versions, and reload API."""
    _CANCEL_EVENT.set()
    worker = _WORKER_THREAD
    if worker is not None and worker.is_alive():
        worker.join(timeout=30.0)

    db_url = database_url or build_database_url()
    if not db_url:
        raise RuntimeError("DATABASE_URL not configured.")
    if db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

    mlflow_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
    target_api = (api_url or os.getenv("API_URL", API_URL)).rstrip("/")
    rep_dir = reports_dir or Path(os.getenv("DRIFT_REPORTS_DIR", str(REPORTS_DIR)))

    engine = create_engine(db_url, pool_pre_ping=True)
    try:
        if engine.dialect.name == "postgresql":
            ensure_drift_tables(engine)
        with engine.begin() as conn:
            if engine.dialect.name == "postgresql":
                conn.execute(
                    text(
                        "TRUNCATE TABLE labels, feature_drift_scores, alerts, model_events, drift_runs, predictions RESTART IDENTITY CASCADE"
                    )
                )
            else:
                for table in (
                    "labels",
                    "feature_drift_scores",
                    "alerts",
                    "model_events",
                    "drift_runs",
                    "predictions",
                ):
                    conn.execute(text(f"DELETE FROM {table}"))
    finally:
        engine.dispose()

    if rep_dir.exists() and rep_dir.is_dir():
        for html_file in rep_dir.glob("drift_report_*.html"):
            html_file.unlink(missing_ok=True)

    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=mlflow_uri)
    target_baseline = (
        str(baseline_version)
        if baseline_version is not None
        else resolve_baseline_version(client, model_name=REGISTERED_MODEL_NAME)
    )
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=CHAMPION_ALIAS,
        version=target_baseline,
    )
    try:
        client.delete_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias=CHALLENGER_ALIAS,
        )
    except Exception:
        pass

    deleted_versions: list[str] = []
    for mv in client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'"):
        ver = str(mv.version)
        if ver == target_baseline:
            continue
        if (mv.tags or {}).get(SOURCE_TAG_KEY) == SIMULATION_SOURCE_VALUE:
            client.delete_model_version(name=REGISTERED_MODEL_NAME, version=ver)
            deleted_versions.append(ver)

    reload_ok, reload_detail = reload_and_verify_api(
        expected_version=target_baseline,
        api_url=target_api,
    )
    if not reload_ok:
        raise RuntimeError(f"API reload verification failed during reset: {reload_detail}")

    _CANCEL_EVENT.clear()
    with _STATE_LOCK:
        _SIM_STATE.update(
            {
                "running": False,
                "scenario": None,
                "shift_mode": None,
                "stage": "idle",
                "progress_rows": 0,
                "total_rows": 0,
                "labels_released": 0,
                "drift_detected": False,
                "perf_degraded": False,
                "alert_fired": False,
                "alert_id": None,
                "retrain_attempts": 0,
                "decision": None,
                "decision_metrics": None,
                "started_at": None,
                "finished_at": None,
                "elapsed_s": None,
                "error": None,
            }
        )

    return {
        "status": "reset",
        "champion_version": target_baseline,
        "challenger_version": None,
        "deleted_simulation_versions": deleted_versions,
        "api_reloaded": True,
        "api_detail": reload_detail,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Simulator service health check."""
    snap = _status_snapshot()
    return {
        "status": "ok",
        "demo_mode": snap["demo_mode"],
        "running": snap["running"],
        "stage": snap["stage"],
    }


@app.get("/simulate/status")
def simulate_status() -> dict[str, Any]:
    """Return current simulation progress, drift/alert state, and decision metrics."""
    return _status_snapshot()


@app.post("/simulate", status_code=202)
def start_simulation(req: SimulateRequest) -> dict[str, Any]:
    """Start an asynchronous drift simulation run when DEMO_MODE=true."""
    global _WORKER_THREAD
    _require_demo_mode()

    scenario_key = req.scenario.strip().lower()
    if scenario_key not in SCENARIO_PRESETS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown scenario {req.scenario!r}; expected one of {sorted(SCENARIO_PRESETS)}.",
        )
    shift_mode = req.shift_mode.strip().lower()
    if shift_mode not in {"sudden", "gradual"}:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid shift_mode {req.shift_mode!r}; expected 'sudden' or 'gradual'.",
        )

    spec = SCENARIO_PRESETS[scenario_key]
    total_rows = int(req.total_rows or spec.default_total_rows)
    cooldown = _get_cooldown_seconds()

    with _STATE_LOCK:
        if _SIM_STATE["running"]:
            raise HTTPException(status_code=409, detail="A simulation is already running.")
        finished_at = _SIM_STATE.get("finished_at")
        if finished_at is not None and cooldown > 0:
            remaining = cooldown - (time.monotonic() - finished_at)
            if remaining > 0:
                raise HTTPException(
                    status_code=429,
                    detail=f"Simulation cooldown active; wait {remaining:.1f}s before starting another run.",
                )

        _CANCEL_EVENT.clear()
        _SIM_STATE.update(
            {
                "running": True,
                "scenario": scenario_key,
                "shift_mode": shift_mode,
                "stage": "replaying",
                "progress_rows": 0,
                "total_rows": total_rows,
                "labels_released": 0,
                "drift_detected": False,
                "perf_degraded": False,
                "alert_fired": False,
                "alert_id": None,
                "retrain_attempts": 0,
                "decision": None,
                "decision_metrics": None,
                "started_at": time.monotonic(),
                "finished_at": None,
                "elapsed_s": 0.0,
                "error": None,
            }
        )
        worker = Thread(
            target=_run_simulation_worker,
            args=(scenario_key, shift_mode, total_rows, req.seed),
            daemon=True,
        )
        _WORKER_THREAD = worker
        worker.start()

    return _status_snapshot()


@app.post("/reset")
def reset_endpoint() -> dict[str, Any]:
    """Reset tables, MLflow aliases, and served API model to baseline when DEMO_MODE=true."""
    _require_demo_mode()
    try:
        return reset_system_state()
    except Exception as exc:
        logger.exception("Reset failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Reset failed: {exc}") from exc
