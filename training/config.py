"""Central configuration for Phase 1 data splitting and baseline training."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass
RAW_DATASET_PATH = PROJECT_ROOT / "Loan_Default.csv"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = Path(os.getenv("DRIFT_REPORTS_DIR", str(ARTIFACTS_DIR / "reports")))

TRAIN_SPLIT_PATH = SPLITS_DIR / "train.csv"
VAL_SPLIT_PATH = SPLITS_DIR / "val.csv"
STREAM_SPLIT_PATH = SPLITS_DIR / "stream_pool.csv"
SPLIT_MANIFEST_PATH = SPLITS_DIR / "split_manifest.json"

ID_COLUMN = "ID"
TARGET_COLUMN = "Status"

# Constant or near-constant (99.98% single-value) columns that carry no signal
# and would otherwise pollute drift reports as perpetual "no drift".
CONSTANT_OR_NEAR_CONSTANT_COLUMNS = [
    "year",
    "construction_type",
    "Secured_by",
    "Security_Type",
]

# Post-decision / post-origination leakage columns excluded from modeling.
# Note: lump_sum_payment=lpsm (2,065 clean rows) defaults 66.25% vs 15.49% for not_lpsm.
LEAKED_COLUMNS = [
    "rate_of_interest",
    "Interest_rate_spread",
    "Upfront_charges",
    "lump_sum_payment",
]

LEAKED_OR_CONSTANT_COLUMNS = CONSTANT_OR_NEAR_CONSTANT_COLUMNS + LEAKED_COLUMNS

# Protected/sensitive attributes excluded from model features to avoid fairness issues,
# retained in split files only as audit metadata for Phase 7 slice checks.
SENSITIVE_AUDIT_COLUMNS = [
    "Gender",
    "age",
]

# Core numeric columns required to avoid null-pattern target leakage on property_value/LTV/dtir1.
# Note: dropping incomplete rows creates selection bias (positive rate shifts 24.64% -> 16.33%).
REQUIRED_NON_NULL_COLUMNS = [
    "income",
    "property_value",
    "LTV",
    "dtir1",
    "term",
]

NUMERIC_FEATURES = [
    "loan_amount",
    "term",
    "property_value",
    "income",
    "Credit_Score",  # Single-feature AUC ~0.503; kept intentionally for benign-drift demos.
    "LTV",
    "dtir1",
]

CATEGORICAL_FEATURES = [
    "loan_limit",
    "approv_in_adv",
    "loan_type",
    "loan_purpose",
    "Credit_Worthiness",
    "open_credit",
    "business_or_commercial",
    "Neg_ammortization",
    "interest_only",
    "occupancy_type",
    "total_units",
    "credit_type",
    "co-applicant_credit_type",
    "submission_of_application",
    "Region",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
PREDICTION_THRESHOLD = 0.5
TRAIN_FRACTION = 0.60
VAL_FRACTION = 0.20
STREAM_FRACTION = 0.20
DEFAULT_LABEL_DELAY_REQUESTS = 500

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}",
)
MLFLOW_EXPERIMENT_NAME = "drift-watchdog-baseline"
REGISTERED_MODEL_NAME = "loan-default-model"
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"

# Phase 4 drift detection configuration
DRIFT_WINDOW_SIZE = int(os.getenv("DRIFT_WINDOW_SIZE", "1000"))
DRIFT_MIN_ROWS = int(os.getenv("DRIFT_MIN_ROWS", "500"))
DRIFT_INTERVAL_SECONDS = int(os.getenv("DRIFT_INTERVAL_SECONDS", "60"))
DRIFT_MAX_HTML_REPORTS = int(os.getenv("DRIFT_MAX_HTML_REPORTS", "20"))
DRIFT_NUM_METHOD = "wasserstein"
DRIFT_CAT_METHOD = "jensenshannon"

# Phase 5 tuned drift decision rule
DRIFT_RULE_NAME = os.getenv("DRIFT_RULE_NAME", "weighted_0.015_t0.10_M3")
DRIFT_FEATURE_THRESHOLD = float(os.getenv("DRIFT_FEATURE_THRESHOLD", "0.10"))
DRIFT_MIN_FEATURES = int(os.getenv("DRIFT_MIN_FEATURES", "1"))
DRIFT_CONSECUTIVE_WINDOWS = int(os.getenv("DRIFT_CONSECUTIVE_WINDOWS", "3"))
DRIFT_MIN_WEIGHTED = float(os.getenv("DRIFT_MIN_WEIGHTED", "0.015"))

# Phase 6 retraining & rolling performance configuration
RETRAIN_MIN_LABELLED = int(os.getenv("RETRAIN_MIN_LABELLED", "2000"))
RETRAIN_RECENT_ROWS = int(os.getenv("RETRAIN_RECENT_ROWS", "5000"))
RETRAIN_OLD_SAMPLE = int(os.getenv("RETRAIN_OLD_SAMPLE", "20000"))
RETRAIN_RECENT_WEIGHT = float(os.getenv("RETRAIN_RECENT_WEIGHT", "3.0"))
RETRAIN_HOLDOUT_FRAC = float(os.getenv("RETRAIN_HOLDOUT_FRAC", "0.3"))
RETRAIN_COOLDOWN_REQUESTS = int(os.getenv("RETRAIN_COOLDOWN_REQUESTS", "5000"))
RETRAIN_EXPERIMENT_NAME = "drift-watchdog-retrain"
MAX_EPISODE_RETRAIN_ATTEMPTS = int(os.getenv("MAX_EPISODE_RETRAIN_ATTEMPTS", "2"))

ROLLING_PERF_WINDOW = int(os.getenv("ROLLING_PERF_WINDOW", "2000"))
ROLLING_PERF_MIN_LABELS = int(os.getenv("ROLLING_PERF_MIN_LABELS", "500"))
ROLLING_PERF_ALERT_MIN_LABELS = int(os.getenv("ROLLING_PERF_ALERT_MIN_LABELS", "2000"))
BASELINE_AUC_MEAN = 0.8015
BASELINE_AUC_STD = 0.0196
BASELINE_F1_MEAN = 0.4857
BASELINE_F1_STD = 0.0287

# Phase 7 promotion gate, rollback, and API reload configuration
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
PROMOTE_MIN_F1_MARGIN = float(os.getenv("PROMOTE_MIN_F1_MARGIN", "0.02"))
PROMOTE_MAX_AUC_DROP = float(os.getenv("PROMOTE_MAX_AUC_DROP", "0.01"))
PROMOTE_MAX_LATENCY_INCREASE = float(os.getenv("PROMOTE_MAX_LATENCY_INCREASE", "0.25"))
PROMOTE_MIN_LATENCY_DIFF_MS = float(os.getenv("PROMOTE_MIN_LATENCY_DIFF_MS", "5.0"))
PROMOTE_MIN_HOLDOUT_ROWS = int(os.getenv("PROMOTE_MIN_HOLDOUT_ROWS", "500"))
PROMOTE_MIN_HOLDOUT_POSITIVES = int(os.getenv("PROMOTE_MIN_HOLDOUT_POSITIVES", "80"))
PROMOTE_BOOTSTRAP_RESAMPLES = int(os.getenv("PROMOTE_BOOTSTRAP_RESAMPLES", "5000"))
AUTO_PROMOTE_CHALLENGER = os.getenv("AUTO_PROMOTE_CHALLENGER", "true").lower() in {"1", "true", "yes"}
AUTO_ROLLBACK_MIN_LABELS = int(os.getenv("AUTO_ROLLBACK_MIN_LABELS", "2000"))

# Phase 9 interactive drift simulation & public demo safety configuration
BASELINE_MODEL_VERSION = os.getenv("BASELINE_MODEL_VERSION", "3")
BASELINE_TAG_KEY = "baseline"
BASELINE_TAG_VALUE = "true"
SOURCE_TAG_KEY = "source"
SIMULATION_SOURCE_VALUE = "simulation"
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() in {"1", "true", "yes"}
SIMULATOR_URL = os.getenv("SIMULATOR_URL", "http://127.0.0.1:8001")
SIMULATE_COOLDOWN_SECONDS = int(os.getenv("SIMULATE_COOLDOWN_SECONDS", "10"))
SIMULATE_ADVISORY_LOCK_KEY = 90210
CONCEPT_DRIFT_LTV_CUTOFF = float(os.getenv("CONCEPT_DRIFT_LTV_CUTOFF", "75.0"))
CONCEPT_DRIFT_FLIP_PROB = float(os.getenv("CONCEPT_DRIFT_FLIP_PROB", "0.80"))

# Phase 10 admin auth for model reload
ADMIN_TOKEN_HEADER = "X-Admin-Token"
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
