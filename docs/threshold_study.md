# Phase 5: Drift Threshold Study & Rule Selection

- **Reproducible seed:** `42`
- **Drift statistics:** Wasserstein distance (normalized std) for numeric features & `default_probability`; Jensen-Shannon divergence for categorical features.
- **Stable sweep:** `20` shuffled passes over `stream_pool.csv` (`24` disjoint `1000`-row windows/pass = **`480` stable windows**).
- **Baseline stable AUC:** `0.8015` ± `0.0196` (`2σ_AUC = 0.0392`).
- **Baseline stable F1 (at `0.5`):** `0.4857` ± `0.0287` (`2σ_F1 = 0.0574`); baseline predicted default rate: `27.39%`.
- **Actionable shift definition:** A shift is **actionable** if either its `AUC drop > 0.0392` (`2σ_AUC`) **or** its `F1 drop > 0.0574` (`2σ_F1`).
- **Delay methodology:** Delay is measured in requests from shift start to first alert, with a hop of 500 rows.

## Champion AUC Reconciliation (`v3` XGBoost, 22 Features)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| MLflow `v3` logged `val_roc_auc` | `0.8116` | Retrained 22-feature model (`0.8238` was pre-audit 28-feature model) |
| `auc_val` (`val.csv`) | `0.8116` | Exact match to MLflow `v3` |
| `auc_stream` (`stream_pool.csv`, 24,882 rows) | `0.8012` | Honest out-of-sample AUC (`0` duplicate feature rows shared with `train`) |
| `stable_auc_mean` (480 × 1,000-row windows) | `0.8015` | Matches `auc_stream` within `0.0003` (confirms no window-scoring misalignment) |

## Rule Comparison Table

| Rule | False alarms per 100 stable windows | Median delay: income x2.5 | Median delay: income x1.3 | Delay: loan_type 75% type2 | Delay: multi-feature | Delay: Credit_Score +150 | Missed detections (actionable) | Accuracy recovery |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `any_feat_t0.05_M1` | 73.75 (354/480) | 500 reqs | 500 reqs | 500 reqs | 500 reqs | 500 reqs | 0/2 | *(Phases 6-7)* |
| `any_feat_t0.10_M1` | 6.67 (32/480) | 500 reqs | 500 reqs | 500 reqs | 500 reqs | 500 reqs | 0/2 | *(Phases 6-7)* |
| `any_feat_t0.20_M1` | 0.00 (0/480) | 500 reqs | 1000 reqs | 500 reqs | 500 reqs | 500 reqs | 0/2 | *(Phases 6-7)* |
| `K2_t0.10_M1` | 0.00 (0/480) | Missed (>4000) | Missed (>4000) | Missed (>4000) | 500 reqs | Missed (>4000) | 1/2 | *(Phases 6-7)* |
| `K1_t0.10_M2` | 0.42 (2/480) | 1000 reqs | 1000 reqs | 1000 reqs | 1000 reqs | 1000 reqs | 0/2 | *(Phases 6-7)* |
| `K1_t0.10_M3` | 0.00 (0/480) | 1500 reqs | 1500 reqs | 1500 reqs | 1500 reqs | 1500 reqs | 0/2 | *(Phases 6-7)* |
| `weighted_0.015_t0.10_M2` | 0.42 (2/480) | 1000 reqs | 1000 reqs | 1000 reqs | 1000 reqs | Missed (>4000) | 0/2 | *(Phases 6-7)* |
| `weighted_0.015_t0.10_M3` | 0.00 (0/480) | 1500 reqs | 1500 reqs | 1500 reqs | 1500 reqs | Missed (>4000) | 0/2 | *(Phases 6-7)* |
| `share10_t0.10_M2` | 0.00 (0/480) | Missed (>4000) | Missed (>4000) | Missed (>4000) | 1000 reqs | Missed (>4000) | 1/2 | *(Phases 6-7)* |
| `pred_only_t0.10_M1` | 0.00 (0/480) | 1000 reqs | 1500 reqs | 500 reqs | 500 reqs | Missed (>4000) | 0/2 | *(Phases 6-7)* |
| `pred_only_t0.10_M2` | 0.00 (0/480) | 1500 reqs | Missed (>4000) | 1000 reqs | 1000 reqs | Missed (>4000) | 0/2 | *(Phases 6-7)* |

## Severity, AUC/F1 Damage & Scenario Sweep

| Scenario | Mean AUC | AUC drop | F1 drop (`@0.5`) | Pred default rate | Actionable by F1 (`> 2σ_F1`) | Actionable (`AUC or F1 > 2σ`) | `any_feat_t0.10_M1` | `K2_t0.10_M1` | `weighted_0.015_t0.10_M3` | `pred_only_t0.10_M2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| income x1.1 | 0.7929 | +0.0086 | +0.0012 | 26.43% | No | No | 1000 reqs | Missed (>4000) | 2000 reqs | Missed (>4000) |
| income x1.3 | 0.7897 | +0.0118 | -0.0027 | 24.87% | No | No | 500 reqs | Missed (>4000) | 1500 reqs | Missed (>4000) |
| income x1.6 | 0.7860 | +0.0155 | +0.0074 | 23.78% | No | No | 500 reqs | Missed (>4000) | 1500 reqs | 1500 reqs |
| income x2.5 | 0.7748 | +0.0266 | +0.0175 | 22.85% | No | No | 500 reqs | Missed (>4000) | 1500 reqs | 1500 reqs |
| income x1.6 gradual | 0.7885 | +0.0130 | +0.0037 | 24.47% | No | No | 1000 reqs | Missed (>4000) | 2000 reqs | 3500 reqs |
| income x2.5 gradual | 0.7803 | +0.0212 | +0.0119 | 23.44% | No | No | 500 reqs | Missed (>4000) | 1500 reqs | 2000 reqs |
| loan_type -> 75% type2 | 0.7473 | +0.0542 | +0.1000 | 48.83% | Yes | Yes | 500 reqs | Missed (>4000) | 1500 reqs | 1000 reqs |
| multi (inc x1.8, amt x1.6, LTV x1.4) | 0.6349 | +0.1666 | +0.1725 | 78.01% | Yes | Yes | 500 reqs | 500 reqs | 1500 reqs | 1000 reqs |
| Credit_Score +20 | 0.7908 | +0.0107 | +0.0055 | 27.93% | No | No | 1000 reqs | Missed (>4000) | Missed (>4000) | Missed (>4000) |
| Credit_Score +50 | 0.7892 | +0.0123 | +0.0068 | 27.92% | No | No | 500 reqs | Missed (>4000) | Missed (>4000) | Missed (>4000) |
| Credit_Score +150 | 0.7855 | +0.0160 | +0.0157 | 28.29% | No | No | 500 reqs | Missed (>4000) | Missed (>4000) | Missed (>4000) |

## Threshold Tradeoff & Severity Chart

![Threshold Tradeoff Chart](threshold_tradeoff.png)

## Key Findings from Measuring Real AUC & F1 Damage

1. **Single-feature `income` shifts stayed within `2σ` on both AUC (`0.0392`) and F1 (`0.0574`):** `income x2.5` had AUC drop `+0.0266`, F1 drop `+0.0175`, and predicted default rate `22.85%` (vs baseline `27.39%`); `income x1.3` had AUC drop `+0.0118` and F1 drop `-0.0027`. Because `income` contributes `1.94%` of XGBoost importance, correlated underwriting features compensate.
2. **Categorical (`loan_type -> 75% type2`) and multi-feature (`multi`) shifts caused true actionable damage:** `loan_type -> 75% type2` dropped AUC by `+0.0542` and F1 by `+0.1000` (predicted default rate `48.83%`); `multi` dropped AUC by `+0.1666` and F1 by `+0.1725` (predicted default rate `78.01%`).
3. **Where `K2` rules help vs. hurt:** `K2_t0.10_M1` detects the multi-feature shift in 1 hop (`500 reqs`), showing `K2` works when several features drift together — **but `K2` completely misses the actionable single-feature categorical shift (`loan_type -> 75% type2`)**.

## Chosen Default Rule

- **Selected rule:** **`weighted_0.015_t0.10_M3`** (`feature_threshold=0.10`, `min_drifted_features=1`, `min_weighted_drift=0.015`, `consecutive_windows=3`).
- **Why this rule:**
  1. **Zero observed false alarms on 480 stable windows** (`0/480`, `0.00/100`, rule-of-three 95% upper bound `<= 0.625%`), vs `6.67/100` for `any_feat_t0.10_M1`.
  2. **Zero missed actionable shifts (`0/2`):** Catches both the categorical `loan_type -> 75% type2` shift (`1500 reqs`) and the multi-feature shift (`1500 reqs`), unlike `K2`/`share10` which miss `loan_type`.
  3. **Avoids needless retraining on `Credit_Score` (AUC drop `+0.0160` < `2σ`):** XGBoost assigns `Credit_Score` the lowest importance (`0.0066 < 0.015`), so `Credit_Score +150` fires `any_feat_t0.10_M1` and `K1_t0.10_M3`, but **never fires `weighted_0.015_t0.10_M3`**.

## Honest Limitations & Concept Drift Gap

1. **Correlated overlapping passes:** The `480` stable windows come from `20` shuffled passes of the same 24,882-row stream pool, so passes share underlying rows and are not 480 independent samples.
2. **Optimistic lower bound on false alarms:** `stream_pool.csv` was randomly split from the same 2019 distribution as `train.csv`; real production traffic has seasonality and upstream noise, so real false-alarm rates will be higher.
3. **Rule-of-three bound for zero alarms:** Observing `0` false alarms in `480` windows implies a 95% upper confidence bound of roughly `3 / 480 = 0.625%`, not literally `0%`.
4. **Concept drift blind spot:** All rules in this study inspect only input features $P(X)$ and prediction distributions $P(\hat{Y})$. If $P(Y \mid X)$ changes with $X$ unchanged, input/prediction drift tests can stay silent; confirming real damage requires delayed true labels (`labels` table, arriving after 500 requests) and a rolling F1/AUC check in Phase 6.
