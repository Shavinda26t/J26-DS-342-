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
- **Horizon:** failure within 30 days. Labelling, splitting and `09b` can also
  produce 7- and 14-day versions, which were explored during development. The
  thesis, the reported results and the dashboard use the 30-day model only.

## Setup

```bash
pip install -r requirements.txt
```

The versions are pinned to the ones the results were produced with (Python
3.13). Keep them: the saved 30-day model is a pickled `XGBClassifier`, so a
different xgboost or scikit-learn version may fail to load it or give
different SHAP values.

Put the raw Backblaze daily CSVs here (this folder is git-ignored):

```
data/raw/Q4_2025/data_Q3_2025/*.csv
data/raw/Q4_2025/data_Q4_2025/*.csv
```

`run_pipeline.py` runs the scripts in order (see [Full run](#full-run)).
A single script can also be run on its own from the component root, for
example `python scripts/01_dataset_audit.py`. Each script's settings, such as paths,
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
| `09b_train_xgboost_reference.py` | Train the baseline XGBoost. Set `HORIZON = 30` at the top of the script (7 and 14 are supported but not used) | `models/reference_model/30d/`, `results/reference_model/30d/` |
| `09c_tune_xgboost_30d.py` | Optuna tuning for 30 days (comparison only; SHAP uses the 09b model) | `models/tuned_reference_model/30d/`, `results/tuned_reference_model/30d/` |
| `14_reference_model_metrics_by_month.py` | Validation and test metrics by month for each trained horizon | `results/reference_model/metrics_by_month_summary.csv` |
| `14b_reference_model_operational_report.py` | 30-day model: lift over base rate, drive-cluster bootstrap CIs, daily top-K alert metrics, and a rolling-origin backtest (evaluation only) | `results/reference_model/operational_report/` |
| `16c_recall_tradeoff_30d.py` | 30-day model: drive-level recall versus false alarms across thresholds, compared with a counter-change rule; silent-failure count (evaluation only) | `results/reference_model/recall_tradeoff/` |
| `16d_recall_tradeoff_figure.py` | Figure for the 16c trade-off | `figures/reference_model/recall_tradeoff_30d.png` |
| `16e_calibration_30d.py` | Calibration of the 30-day model's probabilities; fits the calibrator the dashboard uses (October), evaluated on November | `results/reference_model/calibration/`, `models/reference_model/30d/calibrator.json` |
| `15_retrain_reference_early_stopping.py` | Early-stopping retrain experiment (comparison only) | `results/reference_model_retrain/` |

### Stage 5: SHAP explanations (30-day horizon)

| Script | Purpose | Main output |
|---|---|---|
| `10a_global_shap_30d.py` | Global SHAP importance, population-wide and failure-focused | `results/shap/30d/`, `figures/shap/30d/` |
| `10b_local_shap_30d.py` | Local SHAP for representative drives | `results/shap/30d/local/` |
| `16b_shap_stability_30d.py` | Stability of SHAP explanations across retrained models and across consecutive days (evaluation only) | `results/shap/30d/stability/` |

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
| `16a_matched_att_sensitivity.py` | E-value sensitivity of the matched ATT to unmeasured confounding, next to post-matching covariate balance | `results/causal_effect/sensitivity/` |
| `16f_placebo_dose_response.py` | Placebo treatments, a negative-control exposure (CRC errors) and dose-response of the matched ATT, using the 12f matching re-implemented and checked against its pairs | `results/causal_effect/placebo_dose_response/`, `figures/causal_effect/placebo_dose_response.png` |

`scripts/legacy/12d_prepare_incident_risksets.py` and
`scripts/legacy/12e_date_aware_riskset_matching.py` are the first matching attempt. `12f` replaced them: it rebuilds each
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
| `13f_integrated_leading_indicator_evidence.py` | Build the integrated evidence matrix and classify factors as leading-indicator candidates (output names keep the earlier `root_cause` wording) | `results/integrated_evidence/root_cause_matrix/` |
| `13g_final_c3_visualizations.py` | Final figures | `figures/integrated_evidence/final/` |
| `13h_local_leading_indicator_explanations.py` | Per-drive explanations that combine local SHAP with factor evidence | `results/integrated_evidence/local_root_cause/` |
| `13i_export_api_dashboard_payloads.py` | JSON payloads for the backend and dashboard | `results/api_exports/` |

### Full run

`run_pipeline.py` holds the run order. It runs each step with the same
Python, stops at the first failure and prints the command to resume, and
writes a timing log to `logs/` (git-ignored).

```bash
python run_pipeline.py --list                 # the steps, grouped by stage
python run_pipeline.py                        # full run
python run_pipeline.py --from 09b --to 16e    # retrain and re-evaluate the model
python run_pipeline.py --from 13a             # rebuild the dashboard payloads
python run_pipeline.py --only 16e             # one step
python run_pipeline.py --from 09b --dry-run   # show what would run
python run_pipeline.py --with-optional        # also run 09c and 15
```

The script numbers do not follow the run order: the evaluation scripts
`14`, `14b`, `16c`, `16d` and `16e` run straight after `09b`, `16b` after the
SHAP stage and `16a`, `16f` after the matching stage. `09c` (Optuna tuning) and `15`
(early-stopping retrain) are optional comparisons; the deployed model does
not depend on them. Re-run from a step whenever its inputs change: later
steps read whatever earlier outputs are on disk.

### Legacy and utility scripts

Superseded scripts are kept in `scripts/legacy/` for reproducibility and are
not part of the pipeline:

- `04_data_preprocessing.py`, `05_smart_validation.py` and
  `06_failure_horizon_labels.py` are the original **Q4-only** pipeline. The Q3 +
  Q4 versions (`04b`, `06b`, `07b`) replaced them, and nothing downstream reads
  their outputs.
- `12d_prepare_incident_risksets.py` and `12e_date_aware_riskset_matching.py`
  are the first matching attempt, replaced by `12f` (see Stage 7).

Utility scripts in `scripts/`:

- `profile_q4_dataset.py` profiles the raw Q4 files in chunks and writes
  `reports/q4_2025_dataset_profile/`.
- `test_dataset_access.py` is a quick check that the raw data folder can be read.

## Key results (current artifacts)

**30-day reference model (`results/reference_model/operational_report/`)**

Failures are rare (0.11–0.16% of drive-days), so PR-AUC is shown next to its
lift over the base rate. The 95% intervals come from a bootstrap that
resamples whole drives, because only 49–57 drives fail in each evaluation
month.

| Split (month) | PR-AUC [95% CI] | Lift over base rate | ROC-AUC | Failing drives |
|---|---|---|---|---|
| Validation (Oct) | 0.139 [0.070–0.236] | 121× | 0.83 | 49 |
| Test (Nov) | 0.096 [0.046–0.182] | 59× | 0.76 | 57 |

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
  Recall is the limit: about half of failing drives are never ranked highly.
  The recall trade-off below shows that this comes mostly from the chosen
  operating point, not from missing signals: only about a quarter of failing
  drives show no change in the core error counters.
- **Recent data helps.** Retrained with October included, the model scores
  0.133 on November, against 0.096 for the deployed model, which was trained
  on Aug–Sep. The intervals overlap, so this suggests rather than proves that
  periodic retraining would help.

**Recall versus false alarms, 30 days
(`results/reference_model/recall_tradeoff/`, figure
`figures/reference_model/recall_tradeoff_30d.png`).** Evaluated per
drive-month: a drive counts as caught if it is flagged on any day in the 30
days before it fails. Results are pooled over Sep–Nov, scoring each month with
a model that never saw it (146 failing drive-months). The rule flags a drive
when reallocated sectors, uncorrectable errors or pending sectors
(`smart_5`, `smart_187`, `smart_197`) changed within the window.

| Approach | Failing drives caught [95% CI] | False-alarm rate (healthy drives) | Precision [95% CI] |
|---|---|---|---|
| Model, deployed threshold (0.136) | 50% [42–58] | 0.26% | 33% [27–41] |
| Model, threshold 0.01 | 64% | 1.7% | 9% |
| Rule, change in last 30 days | 77% [71–84] | 2.1% | 9% [7–10] |
| Rule, change in last 7 days | 76% | 1.7% | 11% |

- **Silent failures put a ceiling on recall.** 33 of 146 failing drives (23%;
  17 of 57 in November) show no change in any core error counter before they
  fail. Neither the model nor the rule can catch these.
- **The operating point sets recall.** The rule catches about three in four
  failing drives but raises about eight times as many false alarms as the
  deployed model. Lowering the model's threshold moves it along the same
  trade-off.
- **What the model adds.** Every drive the model catches is also caught by the
  rule, so a hybrid behaves like the rule. The model's value is precise
  ranking: a short, high-precision list for urgent action, with the rule as a
  broader watch list.

**Two-tier alerting (served by the dashboard).** Each drive gets the highest
level that applies: **Urgent** if the model is at or above its deployed
threshold, **Watch** if not but a core error counter changed in the last 30
days, otherwise **No alert**. Pooled Sep–Nov, per drive-month
(`two_tier_alerting.csv`):

| Level | Share of failing drives | Share of healthy drives | Precision |
|---|---|---|---|
| Urgent | 50% (73 / 146) | 0.26% | 33% |
| Watch | 27% (40 / 146) | 1.9% | 3.7% |
| No alert | 23% (33 / 146) | 97.9% | 0.06% |

Urgent drives fail within 30 days at about 130 times the fleet rate, Watch
drives at about 14 times. Together the two levels catch 77% of failing drives,
the ceiling set by silent failures.

**Calibration, 30 days (`results/reference_model/calibration/`, figure
`figures/reference_model/calibration_30d.png`).** The model is trained with
`scale_pos_weight` ≈ 598, so its raw output is a ranking score, not a
probability. On November drive-days:

| Raw score | Drive-days | Observed 30-day failure rate |
|---|---|---|
| below 0.001 | 544,784 | 0.10% (raw average 0.005%) |
| 0.1–0.4 | 366 | 13–29% (close to the score) |
| 0.4–1.0 | 394 | 27–39% (raw average 50–99%) |

So a raw 99% meant about a 30% chance, and the lowest scores understate
risk. Three monotone corrections were fitted on October and tested on
November:

| Method | Brier [95% CI] | ECE | Raw 0.99 maps to | Flagged drive-days: predicted / observed |
|---|---|---|---|---|
| Raw score | 0.00164 [0.00118–0.00216] | 0.00136 | 99% | 53% / 29% |
| Undo the class weight | 0.00162 | 0.00162 | 14% | 2% / 29% |
| Platt scaling | 0.00155 | 0.00060 | 80% | 29% / 29% |
| **Isotonic (selected)** | **0.00151 [0.00109–0.00201]** | **0.00062** | **45%** | **31% / 29%** |

Undoing the class weight analytically fails (the trees saturate), so it is
not used. Isotonic regression is fitted on October rows grouped 100 at a time
by score, so that no step rests on a handful of drives. The dashboard shows
the isotonic estimate as the chance of failure. Ranking, PR-AUC and alerts
use the raw score and do not change. The Brier intervals overlap: calibration
fixes what the number means, not how well the model ranks.

**Matched ATT, failure within 30 days (`results/causal_effect/matched_att/`)**

| Treatment (new event) | Matched pairs | Treated / control failures | ATT (pp) | 95% cluster-bootstrap CI (pp) | McNemar exact p | E-value, lower CI limit |
|---|---|---|---|---|---|---|
| Reported uncorrectable errors | 212 | 30 / 0 | +14.2 | 9.5 – 19.0 | < 0.001 | 14.8 |
| Reallocated sectors | 318 | 7 / 1 | +1.9 | 0.3 – 3.7 | 0.070 | 1.0 |
| Pending sectors | 47 | 3 / 0 | +6.4 | 0.0 – 14.6 (sparse) | 0.250 | 1.0 |

**Sensitivity to unmeasured confounding (`results/causal_effect/sensitivity/`).**
After matching, all 16 baseline covariates (age, temperature, read and write
workload, activity counters, day before the event) have |SMD| < 0.1 (largest
0.086). The E-value is the minimum risk ratio an unmeasured confounder would
need with both the treatment and 30-day failure, beyond those covariates, to
explain the effect away. For new uncorrectable errors it is 14.8 for the lower
95% limit (5.0 with the conservative square-root conversion of the matched-pair
odds ratio) and above 100 for the point estimate. The reallocated and pending
intervals already include no effect, so their E-value is 1.

**Placebo, negative control and dose-response (`results/causal_effect/placebo_dose_response/`).**
`16f` re-implements the 12f matching; it reproduces all 212, 318 and 47 pairs
exactly before running the checks.

- *Placebo treatment.* In each of 500 runs, every real event is replaced by a
  drive with no event on the same date and in the same prior error state,
  matched the 12f way. The placebo effects centre on zero, and the exact McNemar
  test rejects in at most 0.2% of runs, so the design does not create effects
  by itself. No placebo run came near the uncorrectable-error effect.

| Treatment | Real ATT (pp) | Placebo ATT, mean (middle 95%) (pp) | Placebo runs with p < 0.05 |
|---|---|---|---|
| Reported uncorrectable errors | +14.2 | +0.3 (−1.0 to +1.4) | 0% |
| Reallocated sectors | +1.9 | +0.0 (−0.9 to +0.9) | 0.2% |
| Pending sectors | +6.4 | +0.1 (−2.1 to +2.1) | 0% |

- *Negative-control exposure.* A first CRC error increase (failed transfers on
  the cable or backplane, not media damage) is matched in the same way: 83
  pairs, 0 treated vs 1 control failures, ATT −1.2 pp (95% CI −4.0 to 0.0).
  This is the expected null. With 83 pairs it rules out an effect the size
  of the uncorrectable one, not a small effect.
- *Dose-response.* The effect grows with the number of new errors on the
  event day:

| New uncorrectable errors that day | Matched pairs | Treated / control failures | ATT (pp) [95% CI] |
|---|---|---|---|
| 1 | 155 | 17 / 0 | +11.0 [6.4–16.2] |
| 2–4 | 32 | 6 / 0 | +18.8 [6.2–34.4] |
| 5 or more | 25 | 7 / 0 | +28.0 [11.5–45.8] |

  One-sided permutation trend test: p = 0.017. Reallocated sectors rise the
  same way (+1.0, +3.0, +4.3 pp for 8, 16–56 and 64+ sectors) but with 7
  failures the trend is not significant (p = 0.12); pending sectors are too
  sparse to tell (p = 0.37).

**SHAP stability, 30 days (`results/shap/30d/stability/`).** All models
explain the same November rows (908 failure rows, 5,000 sampled non-failure
rows). Shown at the level of the 16 canonical factors; a factor's importance
here is the absolute value of its features' summed SHAP values. The
dashboard's consensus ranking (`13c`) instead adds the features' mean absolute
SHAP values, so ranks differ slightly between the two.

| Comparison | Factor importance, Spearman ρ | Top-5 factors shared | Same top factor, failing drive-days (median) |
|---|---|---|---|
| Random seed: deployed vs 3 retrained seeds | 0.985–0.997 | 5 of 5 | 79% |
| Training period: Aug-only and Aug–Oct vs Aug–Sep | 0.90–0.98 | 4–5 of 5 | 39% |
| Consecutive days, deployed model, 118 drives | – | 90% overlap | 90% |

The fleet-level explanation is stable. Per-drive explanations are steady day
to day but change when the model is retrained on different months. At the
level of the 176 individual features only 5–7 of the top 10 are shared across
training periods, so explanations are reported per factor.

**Stable PCMCI degradation pathway:** an increase in reallocated sectors is
followed by an increase in reported uncorrectable errors the next day
(positive in all 5 seeds, median partial correlation 0.07). The pair is also
linked at lags of 3 and 4 days in every seed, but with a negative sign in 4 of
5 seeds, which fits errors arriving in bursts. The exports label this pair
`MIXED_ACROSS_LAGS`. Their `strongest_lag_days` (1) is the largest-magnitude
lag among lags whose sign agrees in every seed
(`LARGEST_MAGNITUDE_AMONG_SIGN_CONSISTENT_LAGS`); the largest-magnitude lag
of either sign (3) is kept in `largest_magnitude_lag_days`. Most other stable links
connect workload, load-cycle and temperature variables.

## Interpreting the results

- The matched ATT treats an error event as the "treatment". Only a strong
  unmeasured factor (E-value 14.8) could explain the uncorrectable-error effect
  away, and the most plausible one is a hidden physical defect that causes both
  the error and the failure. The right reading is "causally supported leading
  indicator", not a proven physical root cause. The placebo runs, the null
  CRC negative control and the dose-response for uncorrectable errors (`16f`)
  support this reading; none of them can rule out a hidden defect that drives
  both the errors and the failure.
- Failure is not a node in the PCMCI graph, so the temporal evidence describes
  how degradation spreads between SMART attributes. It does not show direct
  links to failure. The two causal streams form a chain: PCMCI shows reallocated
  sectors → reported uncorrectable errors (next day), and the matched ATT shows
  that new uncorrectable errors raise 30-day failure risk (+14.2 pp). Each link
  rests on its own assumptions.
- The predictive and causal evidence overlap only partly. Both point to
  reported uncorrectable errors (2nd by summed SHAP, 5th–6th in the `13c`
  consensus; the only treatment with a clear matched effect). The model's
  other leading factors, temperature and workload, were not tested as
  treatments and have no PCMCI link to failure, so they are neither confirmed
  nor refuted causally.

## Backend integration

The backend (`05_backend`) serves this component from
`results/api_exports/` and `figures/integrated_evidence/final/`. It also reads
the approved feature manifest and `models/reference_model/` for live
prediction. Rerun `13i` after changing any upstream result.

`POST /api/component3/predict` returns an `alert` for each uploaded drive
(`tier`, `reason`, the core counters that changed and their values), an
`alert_summary` with the count per level, and `alert_tiers` with the measured
per-level results, read from
`results/reference_model/recall_tradeoff/recall_tradeoff_summary.json`.
Drives are listed most urgent first. Each `risks.30d` entry carries the raw
`risk_probability` (used for ranking and alerts) and a
`calibrated_probability` from `models/reference_model/30d/calibrator.json`
(`16e`), which the dashboard shows as the chance of failure. The Watch rule needs at least two
readings of `smart_5_raw`, `smart_187_raw` or `smart_197_raw` in the last 30
days; otherwise the response carries a warning.

## Tests

```bash
python -m pytest tests
```

| File | Checks |
|---|---|
| `test_split_integrity.py` | Splits cover the expected months in time order; drives that fail in a later split never appear in an earlier one (the 08b rule) |
| `test_matched_pairs.py` | Every match set is one treated + one control drive on the same date, with the same exact state and the right treatment flags; the published ATT recomputes from the pairs |
| `test_api_exports.py` | Exports keep the fields the backend and frontend read; headline numbers agree across payloads and with the ATT summary; representative cases are labelled consistently |
| `test_pipeline_runner.py` | Every main script is a runner step exactly once and in dependency order; legacy scripts are excluded and still find the component root; every step is documented here |
| `test_sensitivity_and_stability.py` | E-values follow their formula and the matched-pair counts; all covariates are balanced after matching; the SHAP stability summary is well formed and anchored on the deployed model, with no duplicate model in a comparison group; the 16f re-matching reproduces 12f, placebo effects centre on zero, the CRC negative control is null and the uncorrectable dose-response rises |

The split and matching tests read git-ignored data under `data/` and skip
when it is missing. The export tests read committed JSON and always run.
