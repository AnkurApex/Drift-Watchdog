"""Pure drift decision rules (multi-feature, multi-window, importance-weighted)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class RuleParams:
    """Configuration for turning per-feature drift scores into an alarm decision."""

    name: str
    feature_threshold: float = 0.1
    min_drifted_features: int = 1
    min_drifted_share: Optional[float] = None
    consecutive_windows: int = 1
    min_weighted_drift: Optional[float] = None
    prediction_drift_threshold: Optional[float] = None
    require_feature_condition: bool = True


@dataclass(frozen=True)
class WindowEvaluation:
    """Single-window evaluation outcome before multi-window streak check."""

    window_passed_single: bool
    drifted_features: list[str]
    drifted_count: int
    weighted_drift: float
    prediction_drifted: bool


def load_feature_importances(path: Path) -> dict[str, float]:
    """Load normalized raw feature importances JSON saved in Phase 1."""
    if not path.exists():
        raise FileNotFoundError(f"Feature importances file not found at {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): float(v) for k, v in raw.items()}


def evaluate_window(
    scores: dict[str, float],
    importances: dict[str, float],
    params: RuleParams,
    prediction_score: Optional[float] = None,
) -> WindowEvaluation:
    """Evaluate a single window's feature & prediction drift scores against `params`."""
    feature_scores = {k: float(v) for k, v in scores.items() if k != "default_probability"}
    drifted_features = sorted(
        col for col, score in feature_scores.items() if score >= params.feature_threshold
    )
    drifted_count = len(drifted_features)
    weighted_drift = round(
        sum(float(importances.get(col, 0.0)) for col in drifted_features),
        6,
    )

    k_needed = params.min_drifted_features
    if params.min_drifted_share is not None and feature_scores:
        k_needed = max(k_needed, math.ceil(params.min_drifted_share * len(feature_scores)))

    feature_ok = drifted_count >= k_needed
    if params.min_weighted_drift is not None:
        feature_ok = feature_ok and (weighted_drift >= params.min_weighted_drift)

    pred_drifted = (
        prediction_score is not None
        and params.prediction_drift_threshold is not None
        and float(prediction_score) >= params.prediction_drift_threshold
    )

    if params.require_feature_condition:
        window_passed = feature_ok
    elif params.prediction_drift_threshold is not None:
        window_passed = pred_drifted
    else:
        window_passed = False

    return WindowEvaluation(
        window_passed_single=bool(window_passed),
        drifted_features=drifted_features,
        drifted_count=drifted_count,
        weighted_drift=weighted_drift,
        prediction_drifted=bool(pred_drifted),
    )


def check_consecutive(history: list[bool], m: int) -> tuple[int, bool]:
    """Compute trailing consecutive True streak from chronological history and check >= m."""
    if m < 1:
        raise ValueError("consecutive_windows (m) must be >= 1")
    if not history or not history[-1]:
        return 0, False

    streak = 0
    for hit in reversed(history):
        if hit:
            streak += 1
        else:
            break
    return streak, streak >= m

