"""Pydantic schemas for FastAPI loan-default prediction and lifecycle endpoints."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class LoanApplication(BaseModel):
    """Validated input schema for the 22 active model features (7 numeric, 15 categorical)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "loan_amount": 296500.0,
                "term": 360.0,
                "property_value": 418000.0,
                "income": 5760.0,
                "Credit_Score": 710.0,
                "LTV": 70.93,
                "dtir1": 38.0,
                "loan_limit": "cf",
                "approv_in_adv": "nopre",
                "loan_type": "type1",
                "loan_purpose": "p1",
                "Credit_Worthiness": "l1",
                "open_credit": "nopc",
                "business_or_commercial": "nob/c",
                "Neg_ammortization": "not_neg",
                "interest_only": "not_int",
                "occupancy_type": "pr",
                "total_units": "1U",
                "credit_type": "EXP",
                "co-applicant_credit_type": "CIB",
                "submission_of_application": "to_inst",
                "Region": "south",
            }
        },
    )

    # Optional tracking identifier (for joining delayed labels in Phase 3 / Phase 7)
    request_id: Optional[str] = Field(
        default=None,
        min_length=1,
        description="Optional request/loan ID; auto-generated UUID if omitted",
    )

    # 7 numeric features
    loan_amount: float = Field(..., gt=0, description="Requested loan amount")
    term: float = Field(..., gt=0, description="Loan term in months")
    property_value: float = Field(..., gt=0, description="Appraised property value")
    income: float = Field(..., ge=0, description="Applicant monthly income")
    Credit_Score: float = Field(..., ge=300, le=900, description="Credit score (300-900)")
    LTV: float = Field(..., gt=0, description="Loan-to-value ratio (%)")
    dtir1: float = Field(..., ge=0, le=100, description="Debt-to-income ratio (%)")

    # 15 categorical features (4 nullable columns in Loan_Default.csv allow None)
    loan_limit: Optional[str] = Field(default=None, description="Loan limit category (cf / ncf)")
    approv_in_adv: Optional[str] = Field(default=None, description="Pre-approval status (pre / nopre)")
    loan_type: str = Field(..., min_length=1, description="Loan type (type1 / type2 / type3)")
    loan_purpose: Optional[str] = Field(default=None, description="Loan purpose (p1-p4)")
    Credit_Worthiness: str = Field(..., min_length=1, description="Credit worthiness tier (l1 / l2)")
    open_credit: str = Field(..., min_length=1, description="Open credit flag (nopc / opc)")
    business_or_commercial: str = Field(..., min_length=1, description="Business/commercial flag")
    Neg_ammortization: Optional[str] = Field(default=None, description="Negative amortization flag")
    interest_only: str = Field(..., min_length=1, description="Interest-only flag")
    occupancy_type: str = Field(..., min_length=1, description="Occupancy type (pr / sr / ir)")
    total_units: str = Field(..., min_length=1, description="Property unit count (1U-4U)")
    credit_type: str = Field(..., min_length=1, description="Primary applicant credit bureau")
    co_applicant_credit_type: str = Field(
        ...,
        alias="co-applicant_credit_type",
        min_length=1,
        description="Co-applicant credit bureau",
    )
    submission_of_application: str = Field(
        ..., min_length=1, description="Application submission channel"
    )
    Region: str = Field(..., min_length=1, description="Geographic region")


class PredictionResponse(BaseModel):
    """Prediction response payload returned by POST /predict."""

    request_id: str
    default_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: Literal[0, 1]
    model_name: str
    model_alias: str
    model_version: str
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Service health and loaded model metadata returned by GET /health."""

    status: Literal["ok", "degraded"]
    model_name: str
    model_alias: str
    model_version: Optional[str] = None
    run_id: Optional[str] = None
    tracking_uri: str
    loaded_at: Optional[str] = None
    error: Optional[str] = None
    logging_stats: Optional[dict[str, Any]] = None


class ReloadResponse(BaseModel):
    """Reload summary returned by POST /reload."""

    status: Literal["reloaded"]
    model_name: str
    model_alias: str
    previous_version: Optional[str] = None
    current_version: str
    run_id: str
    reloaded_at: str

