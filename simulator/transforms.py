"""Scenario definitions, sudden/gradual shift ramps, and concept-drift transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from simulator.replay import row_to_payload
from training.config import (
    CONCEPT_DRIFT_FLIP_PROB,
    CONCEPT_DRIFT_LTV_CUTOFF,
    ID_COLUMN,
    TARGET_COLUMN,
)


@dataclass(frozen=True)
class ScenarioSpec:
    """Configuration for a drift simulation scenario."""

    name: str
    label: str
    description: str
    income_multiplier: float = 1.0
    loan_amount_multiplier: float = 1.0
    ltv_multiplier: float = 1.0
    concept_drift: bool = False
    concept_ltv_cutoff: float = CONCEPT_DRIFT_LTV_CUTOFF
    concept_flip_prob: float = CONCEPT_DRIFT_FLIP_PROB
    default_total_rows: int = 5000
    expected_outcome: str = "promoted"


SCENARIO_PRESETS: dict[str, ScenarioSpec] = {
    "harmful": ScenarioSpec(
        name="harmful",
        label="Harmful drift (income x1.8, amount x1.6, LTV x1.4)",
        description="Multi-feature shift that degrades F1/AUC and trains a promoted challenger.",
        income_multiplier=1.8,
        loan_amount_multiplier=1.6,
        ltv_multiplier=1.4,
        default_total_rows=5000,
        expected_outcome="promoted",
    ),
    "harmless": ScenarioSpec(
        name="harmless",
        label="Harmless drift (income x2.5)",
        description="Income shift triggers drift alert, challenger trains, gate rejects.",
        income_multiplier=2.5,
        loan_amount_multiplier=1.0,
        ltv_multiplier=1.0,
        default_total_rows=3000,
        expected_outcome="rejected",
    ),
    "concept": ScenarioSpec(
        name="concept",
        label="Concept drift (LTV > 75 label flip)",
        description="Inputs stay unchanged while labels flip for LTV > 75; performance guard fires with 0 drifted features.",
        income_multiplier=1.0,
        loan_amount_multiplier=1.0,
        ltv_multiplier=1.0,
        concept_drift=True,
        concept_ltv_cutoff=CONCEPT_DRIFT_LTV_CUTOFF,
        concept_flip_prob=CONCEPT_DRIFT_FLIP_PROB,
        default_total_rows=3000,
        expected_outcome="performance_guard_fired",
    ),
}


def compute_ramp_progress(
    row_index: int,
    total_rows: int,
    shift_mode: str = "sudden",
    ramp_rows: Optional[int] = None,
) -> float:
    """Return shift interpolation factor alpha in [0.0, 1.0] for sudden or gradual shifts."""
    if shift_mode not in {"sudden", "gradual"}:
        raise ValueError(f"Unsupported shift_mode={shift_mode!r}; expected 'sudden' or 'gradual'.")
    if shift_mode == "sudden":
        return 1.0
    effective_ramp = int(ramp_rows if ramp_rows is not None else max(total_rows, 1))
    if effective_ramp <= 1:
        return 1.0
    return float(min(1.0, max(0.0, row_index / float(effective_ramp - 1))))


def compute_effective_multipliers(
    row_index: int,
    total_rows: int,
    income_multiplier: float = 1.0,
    loan_amount_multiplier: float = 1.0,
    ltv_multiplier: float = 1.0,
    shift_mode: str = "sudden",
    ramp_rows: Optional[int] = None,
) -> tuple[float, float, float]:
    """Interpolate (income, loan_amount, ltv) multipliers linearly for gradual shifts."""
    alpha = compute_ramp_progress(
        row_index=row_index,
        total_rows=total_rows,
        shift_mode=shift_mode,
        ramp_rows=ramp_rows,
    )
    eff_inc = 1.0 + alpha * (income_multiplier - 1.0)
    eff_amt = 1.0 + alpha * (loan_amount_multiplier - 1.0)
    eff_ltv = 1.0 + alpha * (ltv_multiplier - 1.0)
    return eff_inc, eff_amt, eff_ltv


def apply_concept_drift_labels(
    df: pd.DataFrame,
    ltv_cutoff: float = CONCEPT_DRIFT_LTV_CUTOFF,
    flip_prob: float = CONCEPT_DRIFT_FLIP_PROB,
    shift_mode: str = "sudden",
    ramp_rows: Optional[int] = None,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Flip binary target labels probabilistically strictly within `LTV > ltv_cutoff`."""
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Column {TARGET_COLUMN!r} missing from dataframe.")

    rng = np.random.default_rng(seed)
    labels = df[TARGET_COLUMN].astype(int).to_numpy().copy()
    ltv_vals = pd.to_numeric(df.get("LTV"), errors="coerce").to_numpy()
    in_segment = np.isfinite(ltv_vals) & (ltv_vals > float(ltv_cutoff))

    total_rows = len(df)
    draws = rng.random(total_rows)
    for idx in range(total_rows):
        if not in_segment[idx]:
            continue
        alpha = compute_ramp_progress(
            row_index=idx,
            total_rows=total_rows,
            shift_mode=shift_mode,
            ramp_rows=ramp_rows,
        )
        effective_prob = float(flip_prob) * alpha
        if draws[idx] < effective_prob:
            labels[idx] = 1 - labels[idx]
    return labels


def build_scenario_rows(
    pool_df: pd.DataFrame,
    spec: ScenarioSpec,
    total_rows: Optional[int] = None,
    shift_mode: str = "sudden",
    request_id_prefix: str = "sim",
    seed: Optional[int] = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build `/predict` payloads and true/concept-shifted label map for a scenario."""
    n_rows = int(total_rows or spec.default_total_rows)
    if seed is not None:
        sampled = pool_df.sample(n=min(n_rows, len(pool_df)), random_state=seed).reset_index(drop=True)
    else:
        sampled = pool_df.sample(n=min(n_rows, len(pool_df))).reset_index(drop=True)

    if len(sampled) < n_rows:
        sampled = sampled.sample(n=n_rows, replace=True, random_state=seed).reset_index(drop=True)

    target_labels = (
        apply_concept_drift_labels(
            sampled,
            ltv_cutoff=spec.concept_ltv_cutoff,
            flip_prob=spec.concept_flip_prob,
            shift_mode=shift_mode,
            seed=seed,
        )
        if spec.concept_drift
        else sampled[TARGET_COLUMN].astype(int).to_numpy()
    )

    payloads: list[dict[str, Any]] = []
    label_overrides: dict[str, int] = {}
    records = sampled.to_dict(orient="records")
    for idx, row in enumerate(records):
        inc_m, amt_m, ltv_m = compute_effective_multipliers(
            row_index=idx,
            total_rows=n_rows,
            income_multiplier=spec.income_multiplier,
            loan_amount_multiplier=spec.loan_amount_multiplier,
            ltv_multiplier=spec.ltv_multiplier,
            shift_mode=shift_mode,
        )
        payload = row_to_payload(
            row,
            income_multiplier=inc_m,
            loan_amount_multiplier=amt_m,
            ltv_multiplier=ltv_m,
            request_id_prefix=request_id_prefix,
            sequence_idx=idx,
        )
        payloads.append(payload)
        label_overrides[str(payload["request_id"])] = int(target_labels[idx])

    return payloads, label_overrides

