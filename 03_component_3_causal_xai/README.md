# Component 3: Causal Explainable AI for HDD Failure Analysis

Component 3 asks which SMART signals a failure-prediction model relies on, and
which of those signals have evidence of a temporal or causal link to failure.
It combines three independent kinds of evidence into one root-cause evidence
matrix:

| Evidence stream | Question it answers | Method |
|---|---|---|
| Predictive | Which features drive the model's 30-day failure risk? | XGBoost reference model + SHAP (global and local) |
| Temporal | How do degradation signals propagate between SMART attributes over time? | PCMCI (tigramite, RobustParCorr, lags 1–7 days, FDR-BH), 5-seed stability |
| Causal effect | Does a new error event raise 30-day failure risk compared with matched drives? | Same-date, exact-state incident matching → matched ATT with cluster bootstrap |

The causal-effect estimates are observational. They rely on the
measured-confounding and matching assumptions, and they are not proof of
physical causation.

## Scope

- **Data:** Backblaze Hard Drive Stats, Q3 + Q4 2025 (Jul–Dec 2025).
- **Drive model:** `ST12000NM0008` only. Using a single model removes
  manufacturer and firmware confounding.
- **Splits:** event-aware and time-ordered. Train is Aug–Sep 2025, validation is
  Oct 2025, test is Nov 2025.
- **Horizons:** failure within 7, 14 and 30 days. SHAP, causal effects and
  integration use the 30-day horizon.

## Setup

```bash
pip install -r requirements.txt
```

Put the raw Backblaze daily CSVs here (this folder is git-ignored):

```
data/raw/Q4_2025/data_Q3_2025/*.csv
data/raw/Q4_2025/data_Q4_2025/*.csv
```

Every script runs from the component root, for example
`python scripts/01_dataset_audit.py`. Each script's settings, such as paths,
horizons and seeds, are constants at the top of the file. `config/causal_features.csv`
is the only external config, and `11a` reads it.

## Pipeline

Run the stages in order. Scripts marked **audit** only check data and write
reports to `data/interim/`. Nothing downstream reads their outputs, but each one
is a gate: look at its report before going on.

### Stage 1: Dataset audit and model selection

| Script | Purpose | Main output |
|---|---|---|
| `01_dataset_audit.py` | Profile the Q4 2025 files: drive models, row counts, failures | `data/interim/dataset_audit/` |
| `03_smart_attribute_audit.py` | Check SMART attribute availability and quality for `ST12000NM0008` | `data/interim/smart_attribute_audit/` |
| `03b_q3_model_check.py` | **audit**: confirm the selected model is present in Q3 2025 | console |
| `03c_q3_smart_compatibility.py` | **audit**: confirm Q3 SMART columns match the Q4 audit | `data/interim/q3_smart_compatibility/` |

### Stage 2: Preprocessing and labels (Q3 + Q4 combined)

| Script | Purpose | Main output |
|---|---|---|
| `04b_data_preprocessing_q3_q4.py` | Filter to the selected model, clean, and merge Q3 + Q4 | `data/processed/cleaned/ST12000NM0008_Q3_Q4/` |
| `06b_failure_horizon_labels_q3_q4.py` | Label failure within 7, 14 and 30 days | `data/processed/labeled/ST12000NM0008_Q3_Q4/` |
| `06c_validate_failure_events.py` | **audit**: check failure-event consistency | `data/interim/failure_event_validation/` |
| `06d_remove_anomalous_drives.py` | Drop drives with anomalous records | `data/processed/labeled_clean/ST12000NM0008_Q3_Q4/` |
| `07a_temporal_continuity_audit.py` | **audit**: find gaps in each drive's daily history | `data/interim/temporal_continuity/` |
| `07b_combined_duplicate_smart_check.py` | **audit**: find duplicate SMART rows across quarters | `data/interim/combined_smart_validation/` |

### Stage 3: Temporal features and splits

| Script | Purpose | Main output |
|---|---|---|
| `07c_temporal_feature_engineering_q3_q4.py` | Rolling 7/14/30-day mean, max, std and diff features | `data/processed/temporal/ST12000NM0008_Q3_Q4/` |
| `08a_split_readiness_audit.py` | **audit**: check per-month class balance before splitting | `data/interim/split_readiness/` |
| `08b_create_event_aware_splits.py` | Build time-ordered, event-aware train/val/test splits for each horizon | `data/processed/splits/ST12000NM0008_Q3_Q4/{7,14,30}d/` |
| `08c_feature_leakage_audit.py` | Exclude features that leak the label, and write the approved feature manifest | `data/interim/feature_leakage_audit/model_feature_manifest.csv` |

### Stage 4: Reference prediction model

| Script | Purpose | Main output |
|---|---|---|
| `09a_reference_model_readiness.py` | **audit**: check the feature matrix before training | `data/interim/reference_model_readiness/` |
| `09b_train_xgboost_reference.py` | Train the baseline XGBoost. **Run once per horizon**: set `HORIZON = 7`, then `14`, then `30` at the top of the script | `models/reference_model/{h}d/`, `results/reference_model/{h}d/` |
| `09c_tune_xgboost_30d.py` | Optuna tuning for 30 days (comparison only; SHAP uses the 09b model) | `models/tuned_reference_model/30d/`, `results/tuned_reference_model/30d/` |
| `14_reference_model_metrics_by_month.py` | Validation and test metrics by month for every horizon | `results/reference_model/metrics_by_month_summary.csv` |
| `14b_reference_model_operational_report.py` | Lift over base rate, drive-cluster bootstrap CIs, daily top-K alert metrics, and a 30d rolling-origin backtest (evaluation only) | `results/reference_model/operational_report/` |
| `15_retrain_reference_early_stopping.py` | Early-stopping retrain experiment for every horizon (comparison only) | `results/reference_model_retrain/` |

### Stage 5: SHAP explanations (30-day horizon)

| Script | Purpose | Main output |
|---|---|---|
| `10a_global_shap_30d.py` | Global SHAP importance, population-wide and failure-focused | `results/shap/30d/`, `figures/shap/30d/` |
| `10b_local_shap_30d.py` | Local SHAP for representative drives | `results/shap/30d/local/` |

### Stage 6: Temporal causal discovery (PCMCI)

| Script | Purpose | Main output |
|---|---|---|
| `11a_prepare_causal_dataset.py` | Build daily change variables from `config/causal_features.csv` | `data/processed/causal/ST12000NM0008_Q3_Q4/` |
| `11b_finalize_causal_variables.py` | Finalise the causal variable set and its manifest | `data/processed/causal_final/ST12000NM0008_Q3_Q4/` |
| `11c_panel_causal_readiness_audit.py` | **audit**: check the panel is suitable for PCMCI | `data/interim/panel_causal_readiness/` |
| `11d_prepare_pcmci_panel.py` | Sample the 500-drive pilot panel | `data/processed/pcmci_pilot/` |
| `11e_run_pcmci_pilot.py` | Run PCMCI on 12 variables, τ = 1–7, α = 0.05, FDR-BH | `results/causal_discovery/pcmci_pilot/` |
| `11f_pcmci_stability.py` | Repeat PCMCI over 5 sampling seeds (42, 101, 202, 303, 404) and keep the stable links | `results/causal_discovery/pcmci_stability/` |

### Stage 7: Causal effect estimation (matched ATT)

| Script | Purpose | Main output |
|---|---|---|
| `12a_failure_causal_effect_readiness.py` | **audit**: count treatment events and outcomes | `data/interim/failure_causal_effect_readiness/` |
| `12b_prepare_pretreatment_cohort.py` | Build the pre-treatment cohort and the adjustment-variable manifest | `data/processed/causal_effect/pretreatment_failure_cohort.parquet` |
| `12c_propensity_overlap_balance.py` | **audit**: propensity overlap and covariate-balance diagnostics | `data/interim/propensity_diagnostics/`, `figures/causal_effect/propensity/` |
| `12f_history_corrected_incident_matching.py` | Match each new error incident to a control with the same state on the same date, with error history corrected | `data/processed/causal_effect/matched_risksets_refined/` |
| `12g_estimate_matched_att.py` | Matched ATT risk difference, 20,000-iteration bootstrap, exact McNemar test | `results/causal_effect/matched_att/` |
| `12h_clustered_att_robustness.py` | Cluster bootstrap that accounts for reused controls | `results/causal_effect/matched_att_robustness/` |

`12d_prepare_incident_risksets.py` and `12e_date_aware_riskset_matching.py`
are the first matching attempt. `12f` replaced them: it rebuilds each
drive's prior error events from the full daily history, which the first
attempt did not. Nothing in the main pipeline reads
their outputs, but `13a` audits them. Run them only to reproduce the comparison
between the first and corrected matching.

### Stage 8: Evidence integration and export

| Script | Purpose | Main output |
|---|---|---|
| `13a_evidence_source_audit.py` | **audit**: check every upstream evidence file is present and consistent | `data/interim/integrated_evidence/` |
| `13b_create_canonical_factor_mapping.py` | Map SHAP features and PCMCI variables onto canonical SMART factors | `data/interim/integrated_evidence/*_mapping.csv` |
| `13c_global_shap_factor_aggregation.py` | Aggregate SHAP importance by factor | `results/integrated_evidence/global_shap/` |
| `13d_pcmci_temporal_evidence_aggregation.py` | Aggregate stable PCMCI links by factor | `results/integrated_evidence/pcmci_temporal/` |
| `13e_matched_att_evidence_standardization.py` | Put the ATT results on a common evidence scale | `results/integrated_evidence/matched_att/` |
| `13f_integrated_root_cause_evidence.py` | Build the integrated root-cause evidence matrix and candidate classes | `results/integrated_evidence/root_cause_matrix/` |
| `13g_final_c3_visualizations.py` | Final figures | `figures/integrated_evidence/final/` |
| `13h_local_root_cause_explanation_engine.py` | Per-drive explanations that combine local SHAP with factor evidence | `results/integrated_evidence/local_root_cause/` |
| `13i_export_api_dashboard_payloads.py` | JSON payloads for the backend and dashboard | `results/api_exports/` |

### Full run

```bash
python scripts/01_dataset_audit.py
python scripts/03_smart_attribute_audit.py
python scripts/03b_q3_model_check.py
python scripts/03c_q3_smart_compatibility.py
python scripts/04b_data_preprocessing_q3_q4.py
python scripts/06b_failure_horizon_labels_q3_q4.py
python scripts/06c_validate_failure_events.py
python scripts/06d_remove_anomalous_drives.py
python scripts/07a_temporal_continuity_audit.py
python scripts/07b_combined_duplicate_smart_check.py
python scripts/07c_temporal_feature_engineering_q3_q4.py
python scripts/08a_split_readiness_audit.py
python scripts/08b_create_event_aware_splits.py
python scripts/08c_feature_leakage_audit.py
python scripts/09a_reference_model_readiness.py
python scripts/09b_train_xgboost_reference.py   # HORIZON = 7, then 14, then 30
python scripts/09c_tune_xgboost_30d.py           # optional comparison
python scripts/14_reference_model_metrics_by_month.py
python scripts/14b_reference_model_operational_report.py
python scripts/15_retrain_reference_early_stopping.py  # optional comparison
python scripts/10a_global_shap_30d.py
python scripts/10b_local_shap_30d.py
python scripts/11a_prepare_causal_dataset.py
python scripts/11b_finalize_causal_variables.py
python scripts/11c_panel_causal_readiness_audit.py
python scripts/11d_prepare_pcmci_panel.py
python scripts/11e_run_pcmci_pilot.py
python scripts/11f_pcmci_stability.py
python scripts/12a_failure_causal_effect_readiness.py
python scripts/12b_prepare_pretreatment_cohort.py
python scripts/12c_propensity_overlap_balance.py
python scripts/12f_history_corrected_incident_matching.py
python scripts/12g_estimate_matched_att.py
python scripts/12h_clustered_att_robustness.py
python scripts/13a_evidence_source_audit.py
python scripts/13b_create_canonical_factor_mapping.py
python scripts/13c_global_shap_factor_aggregation.py
python scripts/13d_pcmci_temporal_evidence_aggregation.py
python scripts/13e_matched_att_evidence_standardization.py
python scripts/13f_integrated_root_cause_evidence.py
python scripts/13g_final_c3_visualizations.py
python scripts/13h_local_root_cause_explanation_engine.py
python scripts/13i_export_api_dashboard_payloads.py
```

### Legacy and utility scripts

- `04_data_preprocessing.py`, `05_smart_validation.py` and
  `06_failure_horizon_labels.py` are the original **Q4-only** pipeline. The Q3 +
  Q4 versions (`04b`, `06b`, `07b`) replaced them, and nothing downstream reads
  their outputs.
- `profile_q4_dataset.py` profiles the raw Q4 files in chunks and writes
  `reports/q4_2025_dataset_profile/`.
- `test_dataset_access.py` is a quick check that the raw data folder can be read.

## Key results (current artifacts)

**Reference model (`results/reference_model/operational_report/`)**

Failures are rare (0.04–0.16% of drive-days), so PR-AUC is shown next to its
lift over the base rate. The 95% intervals come from a bootstrap that
resamples whole drives, because only 37–57 drives fail in each evaluation
month.

| Horizon | Split (month) | PR-AUC [95% CI] | Lift over base rate | Failing drives |
|---|---|---|---|---|
| 7 days | Validation (Oct) | 0.155 [0.065–0.277] | 375× | 41 |
| 7 days | Test (Nov) | 0.031 [0.009–0.074] | 87× | 37 |
| 14 days | Validation (Oct) | 0.129 [0.059–0.236] | 179× | 43 |
| 14 days | Test (Nov) | 0.056 [0.021–0.126] | 73× | 46 |
| 30 days | Validation (Oct) | 0.139 [0.070–0.236] | 121× | 49 |
| 30 days | Test (Nov) | 0.096 [0.046–0.182] | 59× | 57 |

**Operational view, 30 days, test month.** Each day, an operator checks the
K drives with the highest predicted risk, out of about 18,600:

| Drives checked per day | Share of fleet | Precision of flags | Failing drives caught | Median lead time | False-alarm drives (month) |
|---|---|---|---|---|---|
| 10 | 0.05% | 33% | 18 / 57 (32%) | 9 days | 18 |
| 25 | 0.13% | 27% | 25 / 57 (44%) | 12 days | 61 |
| 50 | 0.27% | 16% | 26 / 57 (46%) | 15.5 days | 167 |
| 100 | 0.54% | 10% | 28 / 57 (49%) | 16 days | 379 |

**Rolling-origin backtest, 30 days.** The 09b hyperparameters are retrained
on an expanding window and scored on the next month. This is evaluation only:
the deployed model is unchanged.

| Train months | Eval month | PR-AUC [95% CI] | Lift | Caught at 25/day |
|---|---|---|---|---|
| Aug | Sep | 0.201 [0.093–0.345] | 191× | 29 / 40 (73%) |
| Aug–Sep | Oct | 0.139 [0.070–0.236] | 121× | 25 / 49 (51%) |
| Aug–Oct | Nov | 0.133 [0.062–0.224] | 82× | 27 / 57 (47%) |

The Aug–Sep → Oct fold reproduces the 09b validation result exactly, which
confirms that the retraining matches the original run.

How to read these results:

- **Wide intervals.** Month-to-month differences are within sampling noise.
  For example, the validation-to-test drop at 30 days (0.139 → 0.096) falls
  inside both intervals. Don't read a single month's PR-AUC as a stable
  property of the model.
- **Strong ranking, modest recall.** With a budget of 25 drives a day, about 1
  in 4 flags is a drive that fails within 30 days, roughly 170× the base rate.
  Recall is the limit: about half of failing drives are never ranked highly,
  which fits drives that fail without warning in their SMART data.
- **The 7-day horizon is the weakest.** Its test PR-AUC interval reaches down
  to about 0.01.
- **Recent data helps.** Retrained with October included, the model scores
  0.133 on November, against 0.096 for the deployed model, which was trained
  on Aug–Sep. The intervals overlap, so this suggests rather than proves that
  periodic retraining would help.

**Matched ATT, failure within 30 days (`results/causal_effect/matched_att/`)**

| Treatment (new event) | Matched pairs | Treated / control failures | ATT (pp) | 95% cluster-bootstrap CI (pp) |
|---|---|---|---|---|
| Reported uncorrectable errors | 212 | 30 / 0 | +14.2 | 9.5 – 19.0 |
| Reallocated sectors | 318 | 7 / 1 | +1.9 | 0.3 – 3.7 |
| Pending sectors | 47 | 3 / 0 | +6.4 | 0.0 – 14.6 (sparse) |

**Stable PCMCI degradation pathway:** reallocated sectors → reported
uncorrectable errors at a 3-day lag. Most other stable links connect
workload, load-cycle and temperature variables.

## Interpreting the results

- The matched ATT treats an error event as the "treatment". Those events are
  probably symptoms of a hidden physical defect that matching on observed SMART
  values cannot adjust for. The right reading is "causally supported leading
  indicator", not a proven physical root cause.
- Failure is not a node in the PCMCI graph, so the temporal evidence describes
  how degradation spreads between SMART attributes. It does not show direct
  links to failure. The two causal streams form a chain: PCMCI shows reallocated
  sectors → reported uncorrectable errors (3-day lag), and the matched ATT shows
  that new uncorrectable errors raise 30-day failure risk (+14.2 pp). Each link
  rests on its own assumptions.
- The predictive and causal evidence overlap only partly. The SHAP top-10 is
  dominated by variability features (SMART 187, 1, 241/242, 194), while the
  causal evidence centres on error counters. This gap is a finding in itself.

## Backend integration

The backend (`05_backend`) serves this component from
`results/api_exports/` and `figures/integrated_evidence/final/`. It also reads
the approved feature manifest and `models/reference_model/` for live
prediction. Rerun `13i` after changing any upstream result.

## Tests

```bash
python -m pytest tests
```

| File | Checks |
|---|---|
| `test_split_integrity.py` | Splits cover the expected months in time order; drives that fail in a later split never appear in an earlier one (the 08b rule) |
| `test_matched_pairs.py` | Every match set is one treated + one control drive on the same date, with the same exact state and the right treatment flags; the published ATT recomputes from the pairs |
| `test_api_exports.py` | Exports keep the fields the backend and frontend read; headline numbers agree across payloads and with the ATT summary; representative cases are labelled consistently |

The split and matching tests read git-ignored data under `data/` and skip
when it is missing. The export tests read committed JSON and always run.
