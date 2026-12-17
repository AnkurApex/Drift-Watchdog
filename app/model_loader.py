"""Thread-safe MLflow model registry loader using aliases (e.g., @champion)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Lock, RLock
from typing import Any, Optional

import pandas as pd

from training.config import (
    CHAMPION_ALIAS,
    FEATURE_COLUMNS,
    MLFLOW_TRACKING_URI,
    NUMERIC_FEATURES,
    PREDICTION_THRESHOLD,
    REGISTERED_MODEL_NAME,
)


@dataclass(frozen=True)
class LoadedModelState:
    """Immutable snapshot of the currently served MLflow model."""

    model: Any
    model_name: str
    model_alias: str
    model_version: str
    run_id: str
    loaded_at: str


class ModelRegistryLoader:
    """Loads and hot-reloads a registered MLflow model by alias with atomic swaps."""

    def __init__(
        self,
        tracking_uri: Optional[str] = None,
        model_name: Optional[str] = None,
        model_alias: Optional[str] = None,
        threshold: float = PREDICTION_THRESHOLD,
    ) -> None:
        self.tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", MLFLOW_TRACKING_URI)
        self.model_name = model_name or os.getenv("MLFLOW_MODEL_NAME", REGISTERED_MODEL_NAME)
        self.model_alias = model_alias or os.getenv("MLFLOW_MODEL_ALIAS", CHAMPION_ALIAS)
        self.threshold = threshold
        self._state_lock = RLock()
        self._reload_lock = Lock()
        self._state: Optional[LoadedModelState] = None
        self._last_error: Optional[str] = None

    @property
    def state(self) -> Optional[LoadedModelState]:
        """Return the currently loaded model state, if available."""
        with self._state_lock:
            return self._state

    @property
    def last_error(self) -> Optional[str]:
        """Return the last load/reload error message, if any."""
        with self._state_lock:
            return self._last_error

    def load(self) -> LoadedModelState:
        """Load the model holding `self.model_alias` off-lock, then swap atomically."""
        import mlflow
        import mlflow.sklearn
        from mlflow import MlflowClient

        with self._reload_lock:
            try:
                mlflow.set_tracking_uri(self.tracking_uri)
                client = MlflowClient(tracking_uri=self.tracking_uri)
                mv = client.get_model_version_by_alias(self.model_name, self.model_alias)
                model_uri = f"models:/{self.model_name}@{self.model_alias}"
                loaded_model = mlflow.sklearn.load_model(model_uri)
                new_state = LoadedModelState(
                    model=loaded_model,
                    model_name=self.model_name,
                    model_alias=self.model_alias,
                    model_version=str(mv.version),
                    run_id=str(mv.run_id),
                    loaded_at=datetime.now(timezone.utc).isoformat(),
                )
            except Exception as exc:
                with self._state_lock:
                    self._last_error = str(exc)
                raise

            with self._state_lock:
                self._state = new_state
                self._last_error = None
            return new_state

    def predict_one(self, features: dict[str, Any]) -> tuple[float, int, LoadedModelState]:
        """Score a single application dictionary and return (probability, label, state)."""
        probs, labels, current = self.predict_batch([features])
        return probs[0], labels[0], current

    def predict_batch(
        self,
        features_list: list[dict[str, Any]],
    ) -> tuple[list[float], list[int], LoadedModelState]:
        """Score a batch of application dictionaries and return (probabilities, labels, state)."""
        with self._state_lock:
            current = self._state
            last_error = self._last_error
        if current is None:
            raise RuntimeError(last_error or "Model is not loaded.")
        if not features_list:
            return [], [], current

        rows = [{col: feats.get(col) for col in FEATURE_COLUMNS} for feats in features_list]
        frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype("float64")

        raw_probs = current.model.predict_proba(frame)[:, 1]
        probs = [float(p) for p in raw_probs]
        labels = [1 if p >= self.threshold else 0 for p in probs]
        return probs, labels, current
