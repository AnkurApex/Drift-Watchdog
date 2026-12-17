"""FastAPI serving application for Drift Watchdog."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, status

from app.model_loader import ModelRegistryLoader
from app.schemas import HealthResponse, LoanApplication, PredictionResponse, ReloadResponse
from db.logger import PostgresPredictionLogger, PredictionLogger, PredictionRecord
from training.config import ADMIN_TOKEN_HEADER

logger = logging.getLogger("drift_watchdog.api")


def create_app(
    loader: ModelRegistryLoader | None = None,
    prediction_logger: PredictionLogger | None = None,
    admin_token: str | None = None,
) -> FastAPI:
    """Build the FastAPI app with injected or default MLflow loader and DB logger."""
    expected_admin_token = admin_token if admin_token is not None else os.getenv("ADMIN_TOKEN", "")
    model_loader = loader or ModelRegistryLoader(
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI"),
        model_name=os.getenv("MLFLOW_MODEL_NAME"),
        model_alias=os.getenv("MLFLOW_MODEL_ALIAS"),
    )
    db_logger = prediction_logger or PostgresPredictionLogger()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model_loader = model_loader
        app.state.prediction_logger = db_logger
        try:
            state = await asyncio.to_thread(model_loader.load)
            logger.info(
                "Loaded %s@%s (version=%s, run_id=%s)",
                state.model_name,
                state.model_alias,
                state.model_version,
                state.run_id,
            )
        except Exception as exc:
            # Keep /health reachable so readiness probes and /reload can recover after MLflow starts.
            logger.warning("Initial model load failed: %s", exc)
        try:
            yield
        finally:
            db_logger.close()

    app = FastAPI(
        title="Drift Watchdog Prediction API",
        version="0.3.0",
        description="Serves whichever loan-default model holds @champion and logs predictions.",
        lifespan=lifespan,
    )
    app.state.model_loader = model_loader
    app.state.prediction_logger = db_logger

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        loader_inst: ModelRegistryLoader = request.app.state.model_loader
        logger_inst: PredictionLogger = request.app.state.prediction_logger
        state = loader_inst.state
        if state is None:
            return HealthResponse(
                status="degraded",
                model_name=loader_inst.model_name,
                model_alias=loader_inst.model_alias,
                tracking_uri=loader_inst.tracking_uri,
                error=loader_inst.last_error or "Model not loaded yet",
                logging_stats=logger_inst.stats(),
            )
        return HealthResponse(
            status="ok",
            model_name=state.model_name,
            model_alias=state.model_alias,
            model_version=state.model_version,
            run_id=state.run_id,
            tracking_uri=loader_inst.tracking_uri,
            loaded_at=state.loaded_at,
            logging_stats=logger_inst.stats(),
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(
        payload: LoanApplication,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> PredictionResponse:
        loader_inst: ModelRegistryLoader = request.app.state.model_loader
        logger_inst: PredictionLogger = request.app.state.prediction_logger
        if loader_inst.state is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model not loaded ({loader_inst.last_error or 'call POST /reload'}).",
            )

        request_id = payload.request_id or str(uuid.uuid4())
        features = payload.model_dump(by_alias=True, exclude={"request_id"})

        # Time model inference only (keep DB logging out of latency_ms).
        start = time.perf_counter()
        prob, label, state = loader_inst.predict_one(features)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        rounded_prob = round(prob, 6)
        if logger_inst.mode != "off":
            record = PredictionRecord(
                request_id=request_id,
                created_at=datetime.now(timezone.utc),
                features=features,
                default_probability=rounded_prob,
                prediction=label,
                model_name=state.model_name,
                model_alias=state.model_alias,
                model_version=state.model_version,
                latency_ms=latency_ms,
            )
            if logger_inst.mode == "sync":
                logger_inst.log_prediction(record)
            else:
                background_tasks.add_task(logger_inst.log_prediction, record)

        return PredictionResponse(
            request_id=request_id,
            default_probability=rounded_prob,
            prediction=label,
            model_name=state.model_name,
            model_alias=state.model_alias,
            model_version=state.model_version,
            latency_ms=latency_ms,
        )

    @app.post("/predict_batch", response_model=list[PredictionResponse], tags=["inference"])
    def predict_batch(
        payloads: list[LoanApplication],
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> list[PredictionResponse]:
        loader_inst: ModelRegistryLoader = request.app.state.model_loader
        logger_inst: PredictionLogger = request.app.state.prediction_logger
        if loader_inst.state is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Model not loaded ({loader_inst.last_error or 'call POST /reload'}).",
            )
        if not payloads:
            return []

        req_ids = [p.request_id or str(uuid.uuid4()) for p in payloads]
        feat_dicts = [p.model_dump(by_alias=True, exclude={"request_id"}) for p in payloads]

        start = time.perf_counter()
        probs, labels, state = loader_inst.predict_batch(feat_dicts)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        now_ts = datetime.now(timezone.utc)
        records: list[PredictionRecord] = []
        responses: list[PredictionResponse] = []
        for req_id, feats, prob, label in zip(req_ids, feat_dicts, probs, labels):
            rounded_prob = round(prob, 6)
            if logger_inst.mode != "off":
                records.append(
                    PredictionRecord(
                        request_id=req_id,
                        created_at=now_ts,
                        features=feats,
                        default_probability=rounded_prob,
                        prediction=label,
                        model_name=state.model_name,
                        model_alias=state.model_alias,
                        model_version=state.model_version,
                        latency_ms=latency_ms,
                    )
                )
            responses.append(
                PredictionResponse(
                    request_id=req_id,
                    default_probability=rounded_prob,
                    prediction=label,
                    model_name=state.model_name,
                    model_alias=state.model_alias,
                    model_version=state.model_version,
                    latency_ms=latency_ms,
                )
            )

        if records:
            if hasattr(logger_inst, "log_predictions_batch"):
                if logger_inst.mode == "sync":
                    logger_inst.log_predictions_batch(records)
                else:
                    background_tasks.add_task(logger_inst.log_predictions_batch, records)
            else:
                for rec in records:
                    if logger_inst.mode == "sync":
                        logger_inst.log_prediction(rec)
                    else:
                        background_tasks.add_task(logger_inst.log_prediction, rec)

        return responses

    @app.post("/reload", response_model=ReloadResponse, tags=["system"])
    def reload_model(request: Request) -> ReloadResponse:
        provided_token = request.headers.get(ADMIN_TOKEN_HEADER, "")
        if not expected_admin_token or not provided_token or not hmac.compare_digest(
            provided_token, expected_admin_token
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Missing or invalid {ADMIN_TOKEN_HEADER} header.",
            )
        loader_inst: ModelRegistryLoader = request.app.state.model_loader
        prev_state = loader_inst.state
        previous_version = prev_state.model_version if prev_state else None
        try:
            new_state = loader_inst.load()
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Failed to reload model '{loader_inst.model_name}@{loader_inst.model_alias}': {exc}",
            ) from exc

        return ReloadResponse(
            status="reloaded",
            model_name=new_state.model_name,
            model_alias=new_state.model_alias,
            previous_version=previous_version,
            current_version=new_state.model_version,
            run_id=new_state.run_id,
            reloaded_at=new_state.loaded_at,
        )

    return app


app = create_app()
