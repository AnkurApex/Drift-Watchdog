-- Phase 3 & Phase 4 schema: predictions, delayed labels, drift runs, and per-feature scores

CREATE TABLE IF NOT EXISTS predictions (
    request_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- 7 numeric features
    loan_amount DOUBLE PRECISION,
    term DOUBLE PRECISION,
    property_value DOUBLE PRECISION,
    income DOUBLE PRECISION,
    credit_score DOUBLE PRECISION,
    ltv DOUBLE PRECISION,
    dtir1 DOUBLE PRECISION,

    -- 15 categorical features (raw strings and NULLs preserved for drift monitoring)
    loan_limit TEXT,
    approv_in_adv TEXT,
    loan_type TEXT,
    loan_purpose TEXT,
    credit_worthiness TEXT,
    open_credit TEXT,
    business_or_commercial TEXT,
    neg_ammortization TEXT,
    interest_only TEXT,
    occupancy_type TEXT,
    total_units TEXT,
    credit_type TEXT,
    co_applicant_credit_type TEXT,
    submission_of_application TEXT,
    region TEXT,

    -- Model output & serving metadata
    default_probability DOUBLE PRECISION NOT NULL,
    prediction SMALLINT NOT NULL,
    model_name TEXT NOT NULL,
    model_alias TEXT NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_model_version
    ON predictions (model_version);

-- Delayed true labels arrive later and join by request_id
CREATE TABLE IF NOT EXISTS labels (
    request_id TEXT PRIMARY KEY REFERENCES predictions(request_id) ON DELETE CASCADE,
    true_label SMALLINT NOT NULL,
    received_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Phase 4: Drift monitoring runs (one row per scheduled/triggered window evaluation)
CREATE TABLE IF NOT EXISTS drift_runs (
    run_id SERIAL PRIMARY KEY,
    run_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    window_start TIMESTAMPTZ NOT NULL,
    window_end TIMESTAMPTZ NOT NULL,
    row_count INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    drifted_features_count INTEGER NOT NULL,
    drifted_features_share DOUBLE PRECISION NOT NULL,
    prediction_drift_score DOUBLE PRECISION,
    prediction_drifted BOOLEAN,
    weighted_drift DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    single_window_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    consecutive_count INTEGER NOT NULL DEFAULT 0,
    rule_triggered BOOLEAN NOT NULL DEFAULT FALSE,
    rule_name TEXT NOT NULL DEFAULT '',
    rolling_labelled_count INTEGER NOT NULL DEFAULT 0,
    rolling_auc DOUBLE PRECISION,
    rolling_f1 DOUBLE PRECISION,
    perf_degraded BOOLEAN NOT NULL DEFAULT FALSE,
    report_path TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_drift_runs_window_end
    ON drift_runs (window_end DESC);

-- Phase 4: Per-feature drift scores in long format (one row per feature per run)
CREATE TABLE IF NOT EXISTS feature_drift_scores (
    id SERIAL PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES drift_runs(run_id) ON DELETE CASCADE,
    feature_name TEXT NOT NULL,
    feature_type TEXT NOT NULL,
    stat_method TEXT NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    drift_score DOUBLE PRECISION NOT NULL,
    drifted BOOLEAN NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feature_drift_scores_run_id
    ON feature_drift_scores (run_id);

CREATE INDEX IF NOT EXISTS idx_feature_drift_scores_feature_name
    ON feature_drift_scores (feature_name, run_id DESC);

-- Phase 6: Drift alert episodes
CREATE TABLE IF NOT EXISTS alerts (
    alert_id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    run_id INTEGER REFERENCES drift_runs(run_id) ON DELETE SET NULL,
    episode_id INTEGER NOT NULL,
    rule_name TEXT NOT NULL,
    weighted_drift DOUBLE PRECISION,
    top_features JSONB,
    window_start TIMESTAMPTZ,
    window_end TIMESTAMPTZ,
    report_path TEXT,
    sent BOOLEAN NOT NULL DEFAULT FALSE,
    send_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_alerts_episode_id
    ON alerts (episode_id DESC);

-- Phase 6 & 7: Retraining, challenger registration, promotion, and rollback events
CREATE TABLE IF NOT EXISTS model_events (
    event_id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    event_type TEXT NOT NULL,
    reason TEXT,
    champion_version TEXT,
    challenger_version TEXT,
    metrics JSONB,
    alert_id INTEGER REFERENCES alerts(alert_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_model_events_created_at
    ON model_events (created_at DESC);

-- Phase 8: Read-only database role for the Streamlit monitoring dashboard
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dashboard_ro') THEN
        CREATE ROLE dashboard_ro LOGIN PASSWORD 'dashboard_ro_local_secret';
    END IF;
END
$$;

GRANT CONNECT ON DATABASE drift_watchdog TO dashboard_ro;
GRANT USAGE ON SCHEMA public TO dashboard_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO dashboard_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO dashboard_ro;
