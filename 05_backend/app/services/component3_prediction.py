import io
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

from fastapi import HTTPException

from app.config import settings
from app.services import component3_service


# ==========================================================
# CONSTANTS (mirrors 07c_temporal_feature_engineering_q3_q4)
# ==========================================================

SMART_FEATURES = [
    "smart_1_raw",
    "smart_4_raw",
    "smart_5_raw",
    "smart_7_raw",
    "smart_9_raw",
    "smart_12_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_192_raw",
    "smart_193_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_199_raw",
    "smart_240_raw",
    "smart_241_raw",
    "smart_242_raw",
]

WINDOWS = [7, 14, 30]

# The thesis uses the 30-day model only. The 7d and 14d reference models
# remain on disk but are not served.
HORIZONS = [30]

MAX_SERIALS = 25

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

SMART_LABELS = {
    "smart_1_raw": "Read Error Rate",
    "smart_4_raw": "Start/Stop Activity",
    "smart_5_raw": "Reallocated Sectors",
    "smart_7_raw": "Seek Error Rate",
    "smart_9_raw": "Power-On Hours",
    "smart_12_raw": "Power Cycle Count",
    "smart_187_raw": "Reported Uncorrectable Errors",
    "smart_188_raw": "Command Timeout",
    "smart_192_raw": "Power-Off Retract Activity",
    "smart_193_raw": "Load/Unload Cycle Count",
    "smart_194_raw": "Temperature",
    "smart_197_raw": "Current Pending Sectors",
    "smart_199_raw": "UDMA CRC Errors",
    "smart_240_raw": "Head Flying Hours",
    "smart_241_raw": "Total LBAs Written",
    "smart_242_raw": "Total LBAs Read",
}

# Canonical 16-factor mapping (source: 13b_create_canonical_factor_mapping,
# identical to factor_evidence_catalog in the exported API payload).
RAW_TO_FACTOR = {
    "smart_1_raw": "READ_ERROR_RATE",
    "smart_4_raw": "START_STOP_ACTIVITY",
    "smart_5_raw": "REALLOCATED_SECTORS",
    "smart_7_raw": "SEEK_ERROR_RATE",
    "smart_9_raw": "DRIVE_AGE",
    "smart_12_raw": "POWER_CYCLE_ACTIVITY",
    "smart_187_raw": "REPORTED_UNCORRECTABLE",
    "smart_188_raw": "COMMAND_TIMEOUT",
    "smart_192_raw": "POWEROFF_RETRACT_ACTIVITY",
    "smart_193_raw": "LOAD_CYCLE_ACTIVITY",
    "smart_194_raw": "TEMPERATURE",
    "smart_197_raw": "PENDING_SECTORS",
    "smart_199_raw": "CRC_ERRORS",
    "smart_240_raw": "HEAD_FLYING_HOURS",
    "smart_241_raw": "WRITE_WORKLOAD",
    "smart_242_raw": "READ_WORKLOAD",
}

FACTOR_NAMES = {
    "READ_ERROR_RATE": "Read Error Rate",
    "START_STOP_ACTIVITY": "Start/Stop Activity",
    "REALLOCATED_SECTORS": "Reallocated Sectors",
    "SEEK_ERROR_RATE": "Seek Error Rate",
    "DRIVE_AGE": "Drive Age / Power-On Hours",
    "POWER_CYCLE_ACTIVITY": "Power Cycle Activity",
    "REPORTED_UNCORRECTABLE": "Reported Uncorrectable Errors",
    "COMMAND_TIMEOUT": "Command Timeout",
    "POWEROFF_RETRACT_ACTIVITY": "Power-Off Retract Activity",
    "LOAD_CYCLE_ACTIVITY": "Load Cycle Activity",
    "TEMPERATURE": "Drive Temperature",
    "PENDING_SECTORS": "Current Pending Sectors",
    "CRC_ERRORS": "CRC / Interface Errors",
    "HEAD_FLYING_HOURS": "Head Flying Hours",
    "WRITE_WORKLOAD": "Write Workload",
    "READ_WORKLOAD": "Read Workload",
}

# Longest-first so smart_1_raw cannot shadow smart_1_raw_xxx handling.
_RAW_BASES = sorted(RAW_TO_FACTOR, key=len, reverse=True)


def _c3_root() -> Path:
    return settings.HDD_PROJECT_ROOT / "03_component_3_causal_xai"


def _load_feature_list() -> List[str]:
    manifest_path = (
        _c3_root()
        / "data"
        / "interim"
        / "feature_leakage_audit"
        / "model_feature_manifest.csv"
    )
    manifest = pd.read_csv(manifest_path)
    return (
        manifest.loc[
            manifest["approved_for_reference_model"] == True,
            "feature",
        ]
        .tolist()
    )


_model_cache: Dict[int, Any] = {}
_threshold_cache: Dict[int, float] = {}
_feature_list_cache: List[str] = []


def _load_model(horizon: int):
    if horizon not in _model_cache:
        model_path = (
            _c3_root()
            / "models"
            / "reference_model"
            / f"{horizon}d"
            / "xgboost_reference.joblib"
        )
        if not model_path.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Reference model for {horizon}d horizon not found on server.",
            )
        _model_cache[horizon] = joblib.load(model_path)
    return _model_cache[horizon]


def _load_threshold(horizon: int) -> float:
    if horizon not in _threshold_cache:
        metrics_path = (
            _c3_root()
            / "results"
            / "reference_model"
            / f"{horizon}d"
            / "metrics.csv"
        )
        metrics = pd.read_csv(metrics_path)
        validation_row = metrics[metrics["split"] == "validation"].iloc[0]
        _threshold_cache[horizon] = float(validation_row["threshold"])
    return _threshold_cache[horizon]


# Calibration (16e_calibration_30d): maps the raw model score, which is
# inflated at the top by scale_pos_weight, to an estimated chance of
# failure within 30 days. Fitted on October 2025. Monotone, so ranking and
# the alert decision (raw score >= threshold) are unchanged.
_calibrator_cache: Dict[int, Any] = {}


def _load_calibrator(horizon: int) -> Dict[str, Any]:
    if horizon not in _calibrator_cache:
        path = (
            _c3_root() / "models" / "reference_model" / f"{horizon}d"
            / "calibrator.json"
        )
        try:
            with open(path) as f:
                _calibrator_cache[horizon] = json.load(f)
        except (OSError, ValueError):
            _calibrator_cache[horizon] = {"method": "raw"}
    return _calibrator_cache[horizon]


def _calibrate(horizon: int, probability: float) -> Dict[str, Any]:
    calibrator = _load_calibrator(horizon)
    method = calibrator.get("method", "raw")
    if method == "isotonic":
        # Isotonic prediction = interpolation between its fitted points,
        # clipped at both ends (identical to IsotonicRegression.predict).
        value = float(np.interp(probability, calibrator["x"], calibrator["y"]))
    elif method == "platt":
        clipped = min(max(probability, 1e-6), 1 - 1e-6)
        z = calibrator["coef"] * np.log(clipped / (1 - clipped)) + calibrator["intercept"]
        value = float(1 / (1 + np.exp(-z)))
    elif method == "weight_correction":
        weight = calibrator["scale_pos_weight"]
        value = probability / (probability + (1 - probability) * weight)
    else:
        method, value = "raw", probability
    return {"method": method, "probability": min(max(value, 0.0), 1.0)}


def _get_feature_list() -> List[str]:
    global _feature_list_cache
    if not _feature_list_cache:
        _feature_list_cache = _load_feature_list()
    return _feature_list_cache


# ==========================================================
# FEATURE ENGINEERING (exact 07c semantics, latest row only)
# ==========================================================


def engineer_latest_rows(df: pd.DataFrame) -> pd.DataFrame:

    work = df.copy()

    work["date"] = pd.to_datetime(work["date"], errors="coerce")

    work = work.dropna(subset=["date", "serial_number"])

    work = work.sort_values(
        ["serial_number", "date"]
    ).reset_index(drop=True)

    for feature in SMART_FEATURES:
        if feature not in work.columns:
            work[feature] = np.nan
        work[feature] = pd.to_numeric(
            work[feature], errors="coerce"
        ).astype("float32")

    # Every uploaded row counts as one observation (07c counts
    # the non-null failure label; uploads are unlabeled).
    work["failure"] = 1

    latest_records = []

    for serial, group in work.groupby("serial_number", sort=False):

        group = group.sort_values("date").reset_index(drop=True)

        record = group.iloc[-1].to_dict()

        # --------------------------------------------------
        # 1-day differences (only when previous row is
        # exactly one calendar day earlier)
        # --------------------------------------------------

        differences = group[SMART_FEATURES].diff()
        previous_gap = group["date"].diff().dt.days
        valid_1d = (previous_gap == 1).to_numpy()

        for feature in SMART_FEATURES:
            values = differences[feature].to_numpy(dtype="float32")
            values[~valid_1d] = np.nan
            record[f"{feature}_diff_1d"] = values[-1]

        # --------------------------------------------------
        # Calendar rolling windows (min_periods: 1 for
        # count/mean/max, 2 for std — same as 07c)
        # --------------------------------------------------

        for window in WINDOWS:

            record[f"observations_{window}d"] = int(
                group.rolling(
                    window=f"{window}D",
                    on="date",
                    min_periods=1,
                )["failure"].count().iloc[-1]
            )

            rolling = group.rolling(
                window=f"{window}D",
                on="date",
                min_periods=1,
            )

            rolling_mean = rolling[SMART_FEATURES].mean()
            rolling_max = rolling[SMART_FEATURES].max()

            rolling_std = group.rolling(
                window=f"{window}D",
                on="date",
                min_periods=2,
            )[SMART_FEATURES].std()

            for feature in SMART_FEATURES:
                record[f"{feature}_mean_{window}d"] = (
                    rolling_mean[feature].iloc[-1]
                )
                record[f"{feature}_std_{window}d"] = (
                    rolling_std[feature].iloc[-1]
                )
                record[f"{feature}_max_{window}d"] = (
                    rolling_max[feature].iloc[-1]
                )

        record["has_sufficient_7d_history"] = bool(
            record["observations_7d"] >= 6
        )
        record["has_sufficient_14d_history"] = bool(
            record["observations_14d"] >= 12
        )
        record["has_sufficient_30d_history"] = bool(
            record["observations_30d"] >= 24
        )

        latest_records.append(record)

    return pd.DataFrame(latest_records)


# ==========================================================
# TWO-TIER ALERTING (mirrors 16c_recall_tradeoff_30d)
# ==========================================================
# URGENT: the 30-day model is at or above its deployed threshold.
# WATCH : the model is below threshold, but a core error counter changed
#         in the last 30 days (its 30-day rolling std is above zero, the
#         rule evaluated in 16c).
# NONE  : neither.

CORE_COUNTERS = ["smart_5_raw", "smart_187_raw", "smart_197_raw"]

WATCH_WINDOW_DAYS = 30

TIER_LABELS = {"URGENT": "Urgent", "WATCH": "Watch", "NONE": "No alert"}

_tier_performance_cache: Dict[str, Any] = {}


def _tier_performance() -> Dict[str, Any]:
    """Measured per-tier results from 16c (pooled out-of-time Sep-Nov).
    Empty if 16c has not been run."""
    if "value" not in _tier_performance_cache:
        path = (
            _c3_root() / "results" / "reference_model" / "recall_tradeoff"
            / "recall_tradeoff_summary.json"
        )
        value: Dict[str, Any] = {}
        try:
            with open(path) as f:
                summary = json.load(f)
            rows = summary.get("two_tier", {}).get("tiers", [])
            for row in rows:
                if row.get("setting") != "B_pooled_out_of_time":
                    continue
                value[row["tier"]] = {
                    "share_of_failing_drives": row["share_of_failing_drives"],
                    "share_of_healthy_drives": row["share_of_healthy_drives"],
                    "precision": row["precision"],
                    "failing_drive_months": row["failing_drive_months"],
                    "drive_months": row["drive_months"],
                }
        except (OSError, ValueError, KeyError):
            value = {}
        _tier_performance_cache["value"] = value
    return _tier_performance_cache["value"]


def _counter_changes(
    record: pd.Series, history: pd.DataFrame
) -> List[Dict[str, Any]]:
    """Core counters whose 30-day rolling std is above zero, with the
    values seen in that window."""
    as_of = pd.Timestamp(record["date"])
    window = history[
        (history["date"] > as_of - pd.Timedelta(days=WATCH_WINDOW_DAYS))
        & (history["date"] <= as_of)
    ]
    changes = []
    for counter in CORE_COUNTERS:
        std = record.get(f"{counter}_std_{WATCH_WINDOW_DAYS}d")
        if std is None or pd.isna(std) or not std > 0:
            continue
        values = window[["date", counter]].dropna()
        first = float(values[counter].iloc[0])
        last = float(values[counter].iloc[-1])
        moved = values[values[counter].diff().fillna(0) != 0]
        changes.append(
            {
                "feature": counter,
                "label": SMART_LABELS[counter],
                "first_value": first,
                "latest_value": last,
                "change": last - first,
                "last_change_date": (
                    moved["date"].iloc[-1].strftime("%Y-%m-%d")
                    if not moved.empty else None
                ),
            }
        )
    return changes


# Data sufficiency: the 30-day model's features are 7-, 14- and 30-day
# rolling statistics. With too few daily readings they collapse to the
# latest value and the score says little about trends.
RECOMMENDED_HISTORY_DAYS = 30
SUFFICIENCY_ORDER = {"insufficient": 0, "limited": 1, "sufficient": 2}


def _data_sufficiency(record: pd.Series, readings_total: int) -> Dict[str, Any]:
    days_7 = int(record["observations_7d"])
    days_30 = int(record["observations_30d"])
    if not record["has_sufficient_7d_history"]:
        level = "insufficient"
        message = (
            f"Only {days_7} day(s) of readings in the last 7 days. The model "
            "needs at least a week of daily readings to see how the drive "
            "is changing, so this result is not reliable. Collect at least "
            f"7 days, ideally {RECOMMENDED_HISTORY_DAYS}."
        )
    elif not record["has_sufficient_30d_history"]:
        level = "limited"
        message = (
            f"{days_30} day(s) of readings in the last 30 days. The 30-day "
            "trend features use a partial window, so the result is less "
            f"reliable until at least 24 of {RECOMMENDED_HISTORY_DAYS} days "
            "are collected."
        )
    else:
        level = "sufficient"
        message = f"{days_30} days of readings in the last 30 days."
    return {
        "level": level,
        "days_in_last_7": days_7,
        "days_in_last_30": days_30,
        "readings_total": int(readings_total),
        "recommended_days": RECOMMENDED_HISTORY_DAYS,
        "message": message,
    }


def _alert_tier(
    record: pd.Series, history: pd.DataFrame, risk: Dict[str, Any]
) -> Dict[str, Any]:
    changes = _counter_changes(record, history)
    observations = int(record.get(f"observations_{WATCH_WINDOW_DAYS}d", 0))

    if risk["flagged"]:
        tier = "URGENT"
        reason = (
            f"The model score ({risk['risk_probability']:.3f}) is at or "
            f"above the deployed threshold "
            f"({risk['decision_threshold']:.3f})."
        )
    elif changes:
        tier = "WATCH"
        reason = (
            "The model's risk is below the threshold, but "
            + ", ".join(c["label"].lower() for c in changes)
            + f" changed in the last {WATCH_WINDOW_DAYS} days."
        )
    else:
        tier = "NONE"
        reason = (
            "The model's risk is below the threshold and reallocated, "
            "uncorrectable and pending sectors did not change in the last "
            f"{WATCH_WINDOW_DAYS} days."
        )

    if tier == "URGENT" and changes:
        reason += (
            " Core error counters also changed: "
            + ", ".join(c["label"].lower() for c in changes) + "."
        )

    return {
        "tier": tier,
        "label": TIER_LABELS[tier],
        "reason": reason,
        "changed_counters": changes,
        "rule_window_days": WATCH_WINDOW_DAYS,
        # The rule needs two readings in the window to see a change.
        "rule_evaluable": observations >= 2,
        "expected_performance": _tier_performance().get(tier),
    }


# ==========================================================
# SHAP + CAUSAL CONTEXT
# ==========================================================

_explainer_cache: Dict[int, Any] = {}


def _get_explainer(horizon: int):
    import shap

    if horizon not in _explainer_cache:
        _explainer_cache[horizon] = shap.TreeExplainer(
            _load_model(horizon)
        )
    return _explainer_cache[horizon]


def _feature_shap_values(horizon: int, row_df: pd.DataFrame):
    """SHAP values for one row against one horizon's model."""

    features = _get_feature_list()

    X_row = row_df.reindex(columns=features).astype("float32")

    shap_values = _get_explainer(horizon).shap_values(X_row)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_row = np.asarray(shap_values).reshape(-1)

    return X_row, shap_row


def _map_feature_to_factor(feature_name: str):
    """176 engineered features -> canonical factor_id (or None)."""

    for raw_base in _RAW_BASES:
        if (
            feature_name == raw_base
            or feature_name.startswith(raw_base + "_")
        ):
            return RAW_TO_FACTOR[raw_base]

    return None


def _top_shap_factors(horizon: int, row_df: pd.DataFrame) -> List[Dict[str, Any]]:

    X_row, shap_row = _feature_shap_values(horizon, row_df)

    features = _get_feature_list()

    order = np.argsort(np.abs(shap_row))[::-1][:5]

    top = []

    for index in order:
        feature_name = features[int(index)]
        smart_base = feature_name.split("_diff_")[0].split("_mean_")[0]
        smart_base = smart_base.split("_std_")[0].split("_max_")[0]
        top.append(
            {
                "feature": feature_name,
                "smart_attribute": smart_base,
                "smart_label": SMART_LABELS.get(smart_base, smart_base),
                "feature_value": float(X_row.iloc[0, int(index)])
                if pd.notna(X_row.iloc[0, int(index)])
                else None,
                "shap_value": float(shap_row[int(index)]),
            }
        )

    return top


def _causal_context(top_factors: List[Dict[str, Any]]) -> List[str]:

    notes = []

    try:
        pathways = component3_service.get_temporal_pathways()
        effects = component3_service.get_matched_effects()
    except HTTPException:
        return [
            "Causal evidence payload unavailable; "
            "showing model-only explanation."
        ]

    factor_ids = set()

    for factor in top_factors:
        mapped = RAW_TO_FACTOR.get(factor["smart_attribute"])
        if mapped:
            factor_ids.add(mapped)

    for pathway in pathways:
        source_id = pathway.get("source_factor_id")
        target_id = pathway.get("target_factor_id")
        if source_id in factor_ids or target_id in factor_ids:
            runs = pathway.get("strongest_detection_rate")
            runs_text = (
                f"{int(round(runs * 5))}/5 PCMCI runs" if runs else "stable"
            )
            notes.append(
                f"Temporal degradation pathway: {pathway.get('source_factor_name')}"
                f" \u2192 {pathway.get('target_factor_name')} "
                f"(temporal dependency, detected in {runs_text}; "
                f"temporal ordering evidence only, not a proven mechanism)."
            )

    for effect in effects:
        if effect.get("factor_id") in factor_ids:
            diff = effect.get("risk_difference_pp")
            if diff is not None:
                notes.append(
                    f"Matched evidence: {effect.get('factor_name')} "
                    f"associated with {diff:+.1f} pp 30-day failure-risk "
                    f"difference (observational ATT, propensity-matched)."
                )

    if not notes:
        notes.append(
            "Top drivers do not map to a factor with stable PCMCI "
            "pathways or matched ATT evidence; treat this as a "
            "model-only prediction."
        )

    return notes


# ==========================================================
# LOCAL FACTOR AGGREGATION + FLEET-EVIDENCE ENRICHMENT
# ==========================================================


def _fleet_evidence_index():
    """Static fleet-level evidence, keyed by factor_id.

    This is READ-ONLY reuse of the precomputed PCMCI pathway and
    matched-ATT payloads. A single-drive upload never triggers new
    PCMCI or matched-ATT analysis; fleet-level research evidence
    stays exactly as exported.
    """

    evidence = {}

    try:
        factors = component3_service.get_factors()
        pathways = component3_service.get_temporal_pathways()
        effects = component3_service.get_matched_effects()
    except HTTPException:
        return {}

    for entry in factors:
        factor_id = entry.get("factor_id")
        if not factor_id:
            continue
        evidence[factor_id] = {
            "category": entry.get("category"),
            "semantic_status": entry.get("semantic_status"),
            "predictive_evidence": entry.get("predictive_evidence"),
            "temporal_evidence": entry.get("temporal_evidence"),
            "matched_failure_risk_evidence": entry.get(
                "matched_failure_risk_evidence"
            ),
            "integrated_evidence": entry.get("integrated_evidence"),
            "temporal_pathways": [],
            "matched_effects": [],
        }

    for pathway in pathways:
        for side, other in (
            ("source_factor_id", "target_factor_id"),
            ("target_factor_id", "source_factor_id"),
        ):
            factor_id = pathway.get(side)
            if factor_id in evidence:
                other_id = pathway.get(other)
                evidence[factor_id]["temporal_pathways"].append(
                    {
                        "subject_factor_id": factor_id,
                        "subject_factor_name": FACTOR_NAMES.get(
                            factor_id, factor_id
                        ),
                        "direction": "outgoing"
                        if side == "source_factor_id"
                        else "incoming",
                        "counterpart_factor_id": other_id,
                        "counterpart_factor_name": FACTOR_NAMES.get(
                            other_id, other_id
                        ),
                        "strongest_detection_rate": pathway.get(
                            "strongest_detection_rate"
                        ),
                        "strongest_sign_consistency": pathway.get(
                            "strongest_sign_consistency"
                        ),
                        "strongest_lag_days": pathway.get(
                            "strongest_lag_days"
                        ),
                    }
                )

    for effect in effects:
        factor_id = effect.get("factor_id")
        if factor_id in evidence:
            evidence[factor_id]["matched_effects"].append(
                {
                    "risk_difference_pp": effect.get("risk_difference_pp"),
                    "cluster_bootstrap_95ci_pp": effect.get(
                        "cluster_bootstrap_95ci_pp"
                    ),
                    "mcnemar_exact_p_value": effect.get(
                        "mcnemar_exact_p_value"
                    ),
                    "evidence_class": effect.get("evidence_class"),
                    "analysis_role": effect.get("analysis_role"),
                    "matched_pairs": effect.get("matched_pairs"),
                    "treated_failures": effect.get("treated_failures"),
                    "control_failures": effect.get("control_failures"),
                    "interpretation": effect.get("interpretation"),
                }
            )

    return evidence


def _local_factor_ranking(
    horizon: int,
    row_df: pd.DataFrame,
    evidence_index: Dict[str, Any],
) -> List[Dict[str, Any]]:

    X_row, shap_row = _feature_shap_values(horizon, row_df)

    features = _get_feature_list()

    factor_totals: Dict[str, float] = {}
    factor_dominant: Dict[str, Dict[str, Any]] = {}

    for index, feature_name in enumerate(features):

        factor_id = _map_feature_to_factor(feature_name)
        if factor_id is None:
            continue

        shap_value = float(shap_row[index])
        abs_value = abs(shap_value)

        factor_totals[factor_id] = (
            factor_totals.get(factor_id, 0.0) + abs_value
        )

        current = factor_dominant.get(factor_id)
        if current is None or abs_value > current["abs_shap"]:
            raw_base = next(
                (base for base in _RAW_BASES
                 if feature_name == base
                 or feature_name.startswith(base + "_")),
                feature_name,
            )
            raw_value = X_row.iloc[0, index]
            factor_dominant[factor_id] = {
                "abs_shap": abs_value,
                "metric": smart_metric_suffix(feature_name, raw_base),
                "smart_attribute": raw_base,
                "smart_label": SMART_LABELS.get(raw_base, raw_base),
                "feature": feature_name,
                "shap_value": shap_value,
                "feature_value": float(raw_value)
                if pd.notna(raw_value)
                else None,
            }

    total_mass = sum(factor_totals.values()) or 1.0

    ranking = []

    for factor_id, total_abs in sorted(
        factor_totals.items(), key=lambda item: item[1], reverse=True
    ):

        dominant = factor_dominant[factor_id]

        fleet = evidence_index.get(factor_id) or {}

        matched = fleet.get("matched_failure_risk_evidence") or {}

        temporal = fleet.get("temporal_evidence") or {}

        predictive = fleet.get("predictive_evidence") or {}

        integrated = fleet.get("integrated_evidence") or {}

        ranking.append(
            {
                "factor_id": factor_id,
                "factor_name": FACTOR_NAMES.get(factor_id, factor_id),
                "category": fleet.get("category"),
                "local_shap_total_abs": round(total_abs, 6),
                "local_shap_share": round(total_abs / total_mass, 6),
                "local_shap_share_pct": round(
                    total_abs / total_mass * 100, 3
                ),
                "local_direction": (
                    "increases_risk"
                    if dominant["shap_value"] >= 0
                    else "decreases_risk"
                ),
                "dominant_metric": dominant["metric"],
                "dominant_feature": dominant["feature"],
                "dominant_feature_value": dominant["feature_value"],
                "dominant_smart_attribute": dominant["smart_attribute"],
                "dominant_smart_label": dominant["smart_label"],
                "fleet_evidence": {
                    "global_shap_rank": predictive.get("consensus_rank"),
                    "global_shap_share_pct": predictive.get(
                        "normalized_shap_share_pct"
                    ),
                    "predictive_band": predictive.get("band"),
                    "temporal_connectivity_class": temporal.get(
                        "connectivity_class"
                    ),
                    "strongest_temporal_relation": temporal.get(
                        "strongest_relation"
                    ),
                    "matched_risk_difference_pp": matched.get(
                        "risk_difference_pp"
                    ),
                    "matched_ci_pp": (
                        fleet.get("matched_effects", [{}])[0].get(
                            "cluster_bootstrap_95ci_pp"
                        )
                        if fleet.get("matched_effects")
                        else None
                    ),
                    "matched_pairs": (
                        fleet.get("matched_effects", [{}])[0].get(
                            "matched_pairs"
                        )
                        if fleet.get("matched_effects")
                        else None
                    ),
                    "matched_treated_failures": (
                        fleet.get("matched_effects", [{}])[0].get(
                            "treated_failures"
                        )
                        if fleet.get("matched_effects")
                        else None
                    ),
                    "matched_control_failures": (
                        fleet.get("matched_effects", [{}])[0].get(
                            "control_failures"
                        )
                        if fleet.get("matched_effects")
                        else None
                    ),
                    "matched_evidence_class": matched.get("evidence_class"),
                    "integrated_classification": integrated.get(
                        "classification"
                    ),
                    "root_cause_candidate": integrated.get(
                        "root_cause_candidate"
                    ),
                    "temporal_pathways": fleet.get("temporal_pathways", []),
                    "matched_effects_detail": fleet.get("matched_effects", []),
                },
            }
        )

    for position, entry in enumerate(ranking, start=1):
        entry["local_rank"] = position

    return ranking


def smart_metric_suffix(feature_name: str, raw_base: str) -> str:
    suffix = feature_name[len(raw_base):].lstrip("_")
    return suffix or "raw"


def _relation_text(relation: Dict[str, Any]) -> str:
    """Human-readable description of one stable fleet PCMCI relation.

    The relation is always expressed source -> target, so the same edge
    never reads differently depending on which endpoint is the subject.
    """

    subject = relation.get("subject_factor_name") or "this factor"
    counterpart = relation.get("counterpart_factor_name") or "an unidentified factor"

    if relation.get("direction") == "outgoing":
        source, target = subject, counterpart
    else:
        source, target = counterpart, subject

    text = f"{source} -> {target}"

    details = []

    lag = relation.get("strongest_lag_days")
    if lag is not None:
        lag_label = int(lag) if float(lag).is_integer() else lag
        details.append(f"strongest lag {lag_label} day(s)")

    rate = relation.get("strongest_detection_rate")
    if rate is not None:
        details.append(f"detected in {round(rate * 5)}/5 resampling runs")

    sign = relation.get("strongest_sign_consistency")
    if sign is not None:
        details.append(f"{round(sign * 100)}% sign consistency")

    if details:
        text += " (" + ", ".join(details) + ")"

    return text


def _deduplicate_relations(
    relations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Keep one entry per unordered factor pair, preferring the strongest.

    Without this, an edge such as "Load Cycle Activity -> Read Workload"
    is reported once for each endpoint, which reads as a duplicated claim.
    """

    best: Dict[tuple, Dict[str, Any]] = {}

    for relation in relations:
        subject = relation.get("subject_factor_name") or ""
        counterpart = relation.get("counterpart_factor_name") or ""
        key = tuple(sorted([subject, counterpart]))

        current = best.get(key)

        if current is None:
            best[key] = relation
            continue

        def strength(item: Dict[str, Any]) -> tuple:
            rate = item.get("strongest_detection_rate")
            sign = item.get("strongest_sign_consistency")
            lag = item.get("strongest_lag_days")
            return (
                rate if rate is not None else 0.0,
                sign if sign is not None else 0.0,
                -(lag if lag is not None else 99),
            )

        if strength(relation) > strength(current):
            best[key] = relation

    return list(best.values())


def _local_root_cause_explanation(
    serial: str,
    as_of_date: str,
    risks: Dict[str, Any],
    ranking: List[Dict[str, Any]],
) -> Dict[str, Any]:

    primary = risks.get("30d") or next(iter(risks.values()), None)

    threshold = primary.get("decision_threshold") if primary else None
    probability = primary.get("risk_probability") if primary else None
    flagged = primary.get("flagged") if primary else None
    calibrated = (
        primary.get("calibrated_probability", probability) if primary else None
    )

    top = ranking[:3]

    # ---------------------------------------------------------------
    # 1) HEADLINE - what the score means for this drive
    # ---------------------------------------------------------------
    if probability is not None:
        if flagged:
            headline = (
                f"Drive {serial} as of {as_of_date} has a model score of "
                f"{probability:.4f} (estimated chance of failure within 30 "
                f"days after calibration: {calibrated * 100:.1f}%). The score is "
                f"above the validation-selected decision threshold of {threshold:.4f} "
                "(chosen for best F1 on the held-out October 2025 split), so "
                "this drive is flagged as high risk. The score is an "
                "out-of-time estimate: the reference model was trained only "
                "on August-September 2025 data, so it has not seen this "
                "drive's own history during training."
            )
        else:
            headline = (
                f"Drive {serial} as of {as_of_date} has a model score of "
                f"{probability:.4f} (estimated chance of failure within 30 "
                f"days after calibration: {calibrated * 100:.1f}%). The score is "
                f"below the validation-selected decision threshold of {threshold:.4f} "
                "(chosen for best F1 on the held-out October 2025 split), so "
                "this drive is not flagged. The score is an out-of-time "
                "estimate: the reference model was trained only on "
                "August-September 2025 data, so it has not seen this drive's "
                "own history during training."
            )
    else:
        headline = (
            f"Drive {serial} as of {as_of_date}: model scoring unavailable "
            "for this upload."
        )

    # ---------------------------------------------------------------
    # 2) DOMINANT DRIVER - what the model reacted to
    # ---------------------------------------------------------------
    if top:
        dominant = top[0]

        direction_word = (
            "increases"
            if dominant["local_direction"] == "increases_risk"
            else "decreases"
        )

        value_text = ""
        if dominant.get("dominant_feature_value") is not None:
            value_text = (
                f", observed at {dominant['dominant_feature_value']:,.2f}"
            )

        smart_attr = str(
            dominant.get("dominant_smart_attribute") or ""
        )
        if smart_attr.startswith("smart_"):
            smart_attr = smart_attr[len("smart_"):]
        if smart_attr.endswith("_raw"):
            smart_attr = smart_attr[: -len("_raw")]
        smart_attr = smart_attr or "n/a"

        driver_text = (
            f"The dominant local driver is {dominant['factor_name']}, which "
            f"carries {dominant['local_shap_share_pct']:.1f}% of this "
            f"drive's local SHAP mass and {direction_word} predicted risk. "
            f"Its strongest single signal was {dominant['dominant_metric']} "
            f"({dominant['dominant_smart_label']}, SMART attribute "
            f"{smart_attr}{value_text})."
        )

        if len(top) > 1:
            others = "; ".join(
                f"{entry['factor_name']} ({entry['local_shap_share_pct']:.1f}%)"
                for entry in top[1:]
            )
            driver_text += (
                f" The remaining local mass sits on {others}, so the "
                "prediction is a multi-factor signal rather than a single "
                "isolated reading."
            )
    else:
        driver_text = (
            "No factor-level local drivers could be mapped for this drive."
        )

    # ---------------------------------------------------------------
    # 3) FLEET ALIGNMENT - does fleet research evidence back this driver
    # ---------------------------------------------------------------
    fleet_sentences: List[str] = []

    if top:
        dominant = top[0]
        fleet = dominant.get("fleet_evidence") or {}

        matched_pp = fleet.get("matched_risk_difference_pp")

        if matched_pp is not None:
            pairs = fleet.get("matched_pairs")
            treated = fleet.get("matched_treated_failures")
            control = fleet.get("matched_control_failures")
            ci = fleet.get("matched_ci_pp")

            parts = [
                f"Fleet-level evidence supports {dominant['factor_name']} as a "
                f"degradation signal: across {pairs if pairs is not None else 'the'} "
                "propensity-matched incident pairs, drives with elevated "
                f"{dominant['factor_name']} failed within 30 days "
            ]

            if treated is not None and control is not None:
                parts.append(
                    f"{treated} times versus {control} for matched controls, "
                )

            parts.append(
                f"a matched failure-risk difference of {matched_pp:+.1f} "
                "percentage points"
            )

            if ci:
                parts.append(
                    f" (clustered-bootstrap 95% CI {ci[0]:.1f} to {ci[1]:.1f} pp)"
                )

            parts.append(".")

            fleet_sentences.append("".join(parts))

        relations = _deduplicate_relations(
            fleet.get("temporal_pathways") or []
        )

        if relations:
            relation_texts = [
                _relation_text(relation) for relation in relations[:3]
            ]
            fleet_sentences.append(
                "The same factor also sits inside a stable fleet-level "
                "temporal pathway detected by PCMCI: "
                + "; ".join(relation_texts)
                + ". These are stable lagged conditional dependencies across "
                "five resampling runs, not proof of a physical mechanism."
            )
        elif matched_pp is None:
            fleet_sentences.append(
                f"The fleet evidence catalog holds no matched failure-risk "
                f"contrast and no stable PCMCI pathway for "
                f"{dominant['factor_name']}, so it behaves as workload / "
                "context signal rather than an established degradation "
                "factor. It should be read as a contributor to the score, "
                "not as a root cause."
            )

        classification = fleet.get("integrated_classification")
        if classification:
            candidate = fleet.get("root_cause_candidate")
            fleet_sentences.append(
                "In the fleet evidence catalog this factor is classified as "
                f"{classification.replace('_', ' ').lower()}"
                + (
                    ", and it is flagged as a leading indicator of failure for "
                    "the fleet population."
                    if candidate
                    else ", and it is not treated as a leading indicator."
                )
            )

        if not flagged:
            fleet_sentences.append(
                "Because the drive is not flagged, no root cause is claimed "
                "for it; the fleet evidence above is context, not a "
                "diagnosis of this drive."
            )
    else:
        fleet_sentences.append(
            "No dominant local driver was available to align against "
            "fleet-level research evidence."
        )

    if fleet_sentences:
        fleet_text = "Fleet-level evidence alignment: " + " ".join(
            fleet_sentences
        )
    else:
        fleet_text = (
            "Fleet-level evidence alignment: the top local drivers do not "
            "map to any factor with strong fleet-level matched or temporal "
            "evidence, so this should be read as a model-only prediction."
        )

    # ---------------------------------------------------------------
    # 4) SUPPORTING DRIVERS - the rest of the local picture
    # ---------------------------------------------------------------
    supporting_bits: List[str] = []

    seen_relations: set = set()

    for entry in top[1:]:
        fleet = entry.get("fleet_evidence") or {}

        note = ""

        matched_pp = fleet.get("matched_risk_difference_pp")
        if matched_pp is not None:
            note = (
                f"matched fleet failure-risk difference {matched_pp:+.1f} pp"
            )

        relation_bits = []
        for relation in _deduplicate_relations(
            fleet.get("temporal_pathways") or []
        ):
            text = _relation_text(relation)
            if text in seen_relations:
                continue
            seen_relations.add(text)
            relation_bits.append(text)

        if relation_bits:
            relation_note = (
                "temporal link " + "; ".join(relation_bits[:2])
            )
            note = f"{note}; {relation_note}" if note else relation_note

        if not note:
            note = "no strong fleet-level matched or temporal evidence"

        supporting_bits.append(
            f"{entry['factor_name']} ({entry['local_shap_share_pct']:.1f}% of "
            f"local SHAP mass, {entry['local_direction'].replace('_', ' ')}) "
            f"- {note}"
        )

    if supporting_bits:
        supporting_text = (
            "Other locally important factors and their fleet alignment: "
            + "; ".join(supporting_bits)
            + "."
        )
    else:
        supporting_text = (
            "No secondary local drivers were significant enough to report."
        )

    # ---------------------------------------------------------------
    # 5) SCOPE - what this explanation is and is not
    # ---------------------------------------------------------------
    scope = (
        f"Scope: this explanation is computed only from the uploaded history "
        f"of drive {serial}. Fleet PCMCI links, matched failure-risk contrasts "
        "and evidence classifications are reused unchanged from the static "
        "research artifacts and are never recomputed per upload. Local SHAP "
        "values are predictive attribution for this drive; they are not "
        "individual causal effects and do not prove that any factor "
        "physically caused failure on this drive."
    )

    # ---------------------------------------------------------------
    # 6) PLAIN-LANGUAGE SUMMARY
    #
    # Short, jargon-free version for a non-technical reader. Every
    # number here is the same number used in the detailed version.
    # ---------------------------------------------------------------
    risk_label = (
        "HIGH RISK" if flagged else "LOW RISK"
    ) if flagged is not None else "UNSCORED"

    if probability is not None:
        # The plain-language chance is the calibrated estimate, not the
        # raw score (16e_calibration_30d).
        pct_value = calibrated * 100
        if pct_value < 0.01:
            chance_text = "less than a 0.01% chance"
            article = "a"
        else:
            pct_text = (
                f"{pct_value:.2f}" if pct_value < 1 else f"{pct_value:.1f}"
            )
            article = (
                "an"
                if pct_text[0] in "8" or pct_text.startswith(("11", "18"))
                else "a"
            )
            chance_text = f"{article} {pct_text}% chance"

        simple_headline = (
            f"{risk_label}: drive {serial} is estimated to have "
            f"{chance_text} of failing within the next 30 days."
        )
    else:
        simple_headline = f"Drive {serial} could not be scored."

    if top:
        dominant = top[0]
        direction_word = (
            "pushes the risk up"
            if dominant["local_direction"] == "increases_risk"
            else "pushes the risk down"
        )
        value_text = ""
        if dominant.get("dominant_feature_value") is not None:
            value_text = (
                f" (currently {dominant['dominant_feature_value']:,.1f})"
            )
        simple_reason = (
            f"The main reason is {dominant['factor_name']}. Its 30-day "
            f"reading{value_text} is what the model reacted to most, and it "
            f"is the biggest single reason the risk score is where it is. "
            f"This factor {direction_word}."
        )
        if len(top) > 1:
            others = ", ".join(
                f"{entry['factor_name']} ({entry['local_shap_share_pct']:.0f}%)"
                for entry in top[1:]
            )
            simple_reason += f" Two other factors also contributed: {others}."

        if not flagged:
            simple_reason = (
                "No failure warning is raised for this drive. "
                + simple_reason
            )
    else:
        simple_reason = "No specific reason could be identified for this drive."

    if top:
        dominant = top[0]
        fleet = dominant.get("fleet_evidence") or {}
        matched_pp = fleet.get("matched_risk_difference_pp")
        ci = fleet.get("matched_ci_pp")

        if matched_pp is not None:
            support_bits = [
                "Our research on the whole drive population supports this: "
                f"drives with high {dominant['factor_name']} failed within 30 "
                f"days about {matched_pp:.0f} percentage points more often "
                "than comparable drives that were healthy on that measure."
            ]
            if ci:
                support_bits.append(
                    f" The confidence range for that figure is "
                    f"{ci[0]:.0f} to {ci[1]:.0f} percentage points."
                )

            relations = _deduplicate_relations(
                fleet.get("temporal_pathways") or []
            )
            if relations:
                relation = relations[0]
                subject = relation.get("subject_factor_name") or ""
                counterpart = relation.get("counterpart_factor_name") or ""
                if relation.get("direction") == "outgoing":
                    source, target = subject, counterpart
                else:
                    source, target = counterpart, subject
                lag = relation.get("strongest_lag_days")
                lag_label = (
                    int(lag)
                    if lag is not None and float(lag).is_integer()
                    else lag
                )
                support_bits.append(
                    f"We also see this in the data over time: {source} tends "
                    f"to change about {lag_label} "
                    f"day{'' if lag_label == 1 else 's'} before {target} "
                    "does, and that pattern held up when we re-ran the "
                    "analysis on different samples of drives."
                )

            simple_support = " ".join(support_bits)
        else:
            simple_support = (
                f"We do not have strong fleet-wide research evidence that "
                f"{dominant['factor_name']} causes failures, so treat it as a "
                "signal worth watching rather than a confirmed cause."
            )
    else:
        simple_support = (
            "No fleet-wide research evidence could be matched to this drive."
        )

    if flagged:
        simple_caveat = (
            "This is a warning sign, not a proven cause. The population "
            "figures come from our research on the whole drive fleet and are "
            "not recalculated for this drive."
        )
    else:
        simple_caveat = (
            "This is a risk estimate, not a diagnosis. The population figures "
            "come from our research on the whole drive fleet and are not "
            "recalculated for this drive."
        )

    return {
        "simple": {
            "headline": simple_headline,
            "reason": simple_reason,
            "support": simple_support,
            "caveat": simple_caveat,
            "text": " ".join(
                [
                    simple_headline,
                    simple_reason,
                    simple_support,
                    simple_caveat,
                ]
            ),
        },
        "headline": headline,
        "dominant_driver": driver_text,
        "fleet_alignment": fleet_text,
        "supporting_drivers": supporting_text,
        "scope": scope,
        "text": " ".join(
            [
                headline,
                driver_text,
                fleet_text,
                supporting_text,
                scope,
            ]
        ),
    }


# ==========================================================
# DYNAMIC VISUALIZATION PAYLOAD
# ==========================================================

# Factors counted as "locally important" for a single uploaded HDD.
LOCAL_IMPORTANCE_SHARE_PCT = 5.0
LOCAL_IMPORTANCE_MAX = 6


def _locally_important_factors(
    ranking: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:

    important = [
        entry
        for entry in ranking
        if entry["local_shap_share_pct"] >= LOCAL_IMPORTANCE_SHARE_PCT
    ][:LOCAL_IMPORTANCE_MAX]

    if not important and ranking:
        important = ranking[:3]

    return important


def _smart_history_traces(
    df: pd.DataFrame,
    serial: str,
    ranking: List[Dict[str, Any]],
    max_factors: int = 5,
    max_points: int = 30,
) -> List[Dict[str, Any]]:
    """30-day raw SMART trajectories for the top local factors."""

    history = df[df["serial_number"] == serial].copy()

    history["date"] = pd.to_datetime(history["date"], errors="coerce")

    history = (
        history.dropna(subset=["date"])
        .sort_values("date")
        .tail(max_points)
    )

    traces = []

    for entry in ranking[:max_factors]:

        attribute = entry["dominant_smart_attribute"]

        if attribute not in df.columns:
            continue

        values = pd.to_numeric(history[attribute], errors="coerce")

        points = [
            {
                "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
                "value": (None if pd.isna(v) else float(v)),
            }
            for d, v in zip(history["date"], values)
        ]

        numeric = [p["value"] for p in points if p["value"] is not None]

        trend = "flat"

        if len(numeric) >= 2:
            change = numeric[-1] - numeric[0]
            span = max(abs(numeric[0]), 1e-9)
            if change > 0.05 * span:
                trend = "increasing"
            elif change < -0.05 * span:
                trend = "decreasing"

        traces.append(
            {
                "factor_id": entry["factor_id"],
                "factor_name": entry["factor_name"],
                "smart_attribute": attribute,
                "smart_label": entry["dominant_smart_label"],
                "local_rank": entry["local_rank"],
                "local_shap_share_pct": entry["local_shap_share_pct"],
                "trend": trend,
                "points": points,
            }
        )

    return traces


def _att_overlay(ranking: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fleet ATT contrasts, with local-HDD relevance flags.

    ATT values are reused verbatim from the static fleet payload;
    only a boolean 'relevant_to_local_hdd' is added per factor.
    """

    important_ids = {
        entry["factor_id"] for entry in _locally_important_factors(ranking)
    }

    local_by_id = {entry["factor_id"]: entry for entry in ranking}

    factors = []

    for entry in ranking:

        fleet = entry["fleet_evidence"]

        att_pp = fleet.get("matched_risk_difference_pp")

        if att_pp is None:
            continue

        factors.append(
            {
                "factor_id": entry["factor_id"],
                "factor_name": entry["factor_name"],
                "risk_difference_pp": att_pp,
                "ci_pp": fleet.get("matched_ci_pp"),
                "evidence_class": fleet.get("matched_evidence_class"),
                "relevant_to_local_hdd": entry["factor_id"] in important_ids,
                "local_shap_share_pct": local_by_id[entry["factor_id"]][
                    "local_shap_share_pct"
                ],
            }
        )

    factors.sort(
        key=lambda item: (not item["relevant_to_local_hdd"],
                          -(item["risk_difference_pp"] or 0))
    )

    return {
        "title": "Fleet Matched Failure-Risk Evidence Relevant to This HDD",
        "disclaimer": (
            "ATT values are fleet-level observational estimates and are "
            "not individual treatment effects for this HDD."
        ),
        "factors": factors,
    }


def _pcmci_overlay(
    pathways: List[Dict[str, Any]],
    ranking: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Static stable PCMCI network + local-HDD highlight flags."""

    important_ids = {
        entry["factor_id"] for entry in _locally_important_factors(ranking)
    }

    local_by_id = {entry["factor_id"]: entry for entry in ranking}

    def node(factor_id: str) -> Dict[str, Any]:
        entry = local_by_id.get(factor_id)
        return {
            "factor_id": factor_id,
            "factor_name": FACTOR_NAMES.get(factor_id, factor_id),
            "locally_important": factor_id in important_ids,
            "local_shap_share_pct": (
                entry["local_shap_share_pct"] if entry else 0.0
            ),
        }

    nodes: Dict[str, Dict[str, Any]] = {}

    edges = []

    for pathway in pathways:

        source = pathway.get("source_factor_id")
        target = pathway.get("target_factor_id")

        if not source or not target:
            continue

        nodes.setdefault(source, node(source))
        nodes.setdefault(target, node(target))

        edges.append(
            {
                "source_factor_id": source,
                "source_factor_name": FACTOR_NAMES.get(source, source),
                "target_factor_id": target,
                "target_factor_name": FACTOR_NAMES.get(target, target),
                "strongest_detection_rate": pathway.get(
                    "strongest_detection_rate"
                ),
                "strongest_sign_consistency": pathway.get(
                    "strongest_sign_consistency"
                ),
                "strongest_lag_days": pathway.get("strongest_lag_days"),
                "relevant_to_local_hdd": (
                    source in important_ids and target in important_ids
                ),
                "touches_local_hdd": (
                    source in important_ids or target in important_ids
                ),
            }
        )

    return {
        "title": "Fleet Temporal Dependency Network with Local HDD Overlay",
        "disclaimer": (
            "Edges are static fleet-level PCMCI temporal dependencies. "
            "Highlighted nodes/edges correspond to factors locally "
            "important for this uploaded HDD's predictive explanation; "
            "PCMCI is never recomputed from a single drive."
        ),
        "nodes": list(nodes.values()),
        "edges": edges,
    }


def _dynamic_root_cause_pathway(
    ranking: List[Dict[str, Any]],
    pathways: List[Dict[str, Any]],
    risks: Dict[str, Any],
) -> Dict[str, Any]:
    """Root-cause-oriented pathway built from local SHAP + fleet evidence."""

    important = _locally_important_factors(ranking)

    important_ids = {entry["factor_id"] for entry in important}

    primary = risks.get("30d") or next(iter(risks.values()), None)

    flagged = bool(primary.get("flagged")) if primary else False

    # Prefer a fleet PCMCI edge where both endpoints are local-important.
    chosen_edge = None

    for pathway in pathways:
        source = pathway.get("source_factor_id")
        target = pathway.get("target_factor_id")
        if source in important_ids and target in important_ids:
            chosen_edge = pathway
            break

    # Otherwise use the strongest local-important factor's own pathway.
    if chosen_edge is None and important:
        lead_id = important[0]["factor_id"]
        for pathway in pathways:
            if (
                pathway.get("source_factor_id") == lead_id
                or pathway.get("target_factor_id") == lead_id
            ):
                chosen_edge = pathway
                break

    steps = []

    edge_source = chosen_edge.get("source_factor_id") if chosen_edge else None
    edge_target = chosen_edge.get("target_factor_id") if chosen_edge else None

    ordered_ids = []

    if edge_source:
        ordered_ids.append(edge_source)
    if edge_target:
        ordered_ids.append(edge_target)

    for entry in important:
        if entry["factor_id"] not in ordered_ids:
            ordered_ids.append(entry["factor_id"])

    local_by_id = {entry["factor_id"]: entry for entry in ranking}

    for factor_id in ordered_ids:

        entry = local_by_id.get(factor_id)

        if entry is None:
            continue

        fleet = entry["fleet_evidence"]

        temporal_support = (
            [p for p in fleet.get("temporal_pathways", [])] != []
            or bool(fleet.get("strongest_temporal_relation"))
        )

        matched_support = (
            fleet.get("matched_risk_difference_pp") is not None
        )

        steps.append(
            {
                "factor_id": factor_id,
                "factor_name": entry["factor_name"],
                "local_contribution_pct": entry["local_shap_share_pct"],
                "local_direction": entry["local_direction"],
                "temporal_support": temporal_support,
                "matched_risk_support": matched_support,
                "matched_risk_difference_pp": fleet.get(
                    "matched_risk_difference_pp"
                ),
                "evidence_classification": fleet.get(
                    "integrated_classification"
                ),
            }
        )

    active = bool(flagged and any(
        step["local_contribution_pct"] >= LOCAL_IMPORTANCE_SHARE_PCT
        and (step["temporal_support"] or step["matched_risk_support"])
        for step in steps
    ))

    if active:
        summary = (
            "Leading-indicator pathway active: locally important "
            "factors for this HDD also carry fleet-level temporal or "
            "matched observational support."
        )
    else:
        summary = (
            "Leading-indicator pathway weak/inactive for this HDD: "
            "no locally important factor carries strong fleet-level "
            "temporal or matched support, or the prediction is not "
            "flagged. No root cause is claimed."
        )

    return {
        "active": active,
        "flagged": flagged,
        "summary": summary,
        "steps": steps,
        "edge": (
            {
                "source_factor_id": edge_source,
                "source_factor_name": FACTOR_NAMES.get(edge_source, edge_source),
                "target_factor_id": edge_target,
                "target_factor_name": FACTOR_NAMES.get(edge_target, edge_target),
                "strongest_detection_rate": chosen_edge.get(
                    "strongest_detection_rate"
                ),
                "strongest_sign_consistency": chosen_edge.get(
                    "strongest_sign_consistency"
                ),
                "strongest_lag_days": chosen_edge.get("strongest_lag_days"),
            }
            if chosen_edge
            else None
        ),
        "scope": (
            "Local contribution is the drive's local SHAP share; temporal "
            "and matched risk support are reused fleet-level observational "
            "estimates, not individual causal effects."
        ),
    }


def _local_evidence_class_summary(
    ranking: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Distribution of locally important factors by evidence class."""

    important = _locally_important_factors(ranking)

    counts: Dict[str, int] = {}

    factors = []

    for entry in important:
        classification = (
            entry["fleet_evidence"].get("integrated_classification")
            or "PREDICTIVE_ONLY"
        )
        counts[classification] = counts.get(classification, 0) + 1
        factors.append(
            {
                "factor_id": entry["factor_id"],
                "factor_name": entry["factor_name"],
                "local_shap_share_pct": entry["local_shap_share_pct"],
                "evidence_classification": classification,
            }
        )

    order = [
        "HIGH_PRIORITY_ROOT_CAUSE_CANDIDATE",
        "SUPPORTING_DEGRADATION_FACTOR",
        "EXPLORATORY_ROOT_CAUSE_CANDIDATE",
        "PREDICTIVE_TEMPORAL_CONTEXT",
        "PREDICTIVE_SIGNAL_REQUIRES_SEMANTIC_REVIEW",
        "PREDICTIVE_ONLY",
    ]

    classes = [
        {"classification": name, "count": counts.get(name, 0)}
        for name in order
        if counts.get(name, 0) > 0
    ]

    for name, count in counts.items():
        if name not in order:
            classes.append({"classification": name, "count": count})

    return {
        "total_local_factors": len(important),
        "classes": classes,
        "factors": factors,
    }


def _build_visual_payload(
    df: pd.DataFrame,
    serial: str,
    ranking: List[Dict[str, Any]],
    pathways: List[Dict[str, Any]],
    risks: Dict[str, Any],
) -> Dict[str, Any]:

    important = _locally_important_factors(ranking)

    importance_flags = {
        entry["factor_id"]: True for entry in important
    }

    local_bars = []

    for entry in ranking[:10]:
        fleet = entry["fleet_evidence"]
        local_bars.append(
            {
                "factor_id": entry["factor_id"],
                "factor_name": entry["factor_name"],
                "local_shap_share_pct": entry["local_shap_share_pct"],
                "local_direction": entry["local_direction"],
                "pcmci_support": bool(
                    fleet.get("temporal_pathways")
                    or fleet.get("strongest_temporal_relation")
                ),
                "matched_att_support": (
                    fleet.get("matched_risk_difference_pp") is not None
                ),
                "integrated_evidence_class": fleet.get(
                    "integrated_classification"
                ),
                "locally_important": entry["factor_id"]
                in importance_flags,
            }
        )

    return {
        "local_factor_bars": local_bars,
        "att_overlay": _att_overlay(ranking),
        "pcmci_overlay": _pcmci_overlay(pathways, ranking),
        "dynamic_root_cause_pathway": _dynamic_root_cause_pathway(
            ranking, pathways, risks
        ),
        "local_evidence_class_summary": _local_evidence_class_summary(
            ranking
        ),
        "smart_history_traces": _smart_history_traces(
            df, serial, ranking
        ),
        "rules": {
            "pcmci_recomputed": False,
            "att_recomputed": False,
            "note": (
                "Fleet PCMCI coefficients and matched ATT values are "
                "reused unchanged; only local overlay flags are added."
            ),
        },
    }


# ==========================================================
# PREDICTION ENTRY POINT
# ==========================================================
def predict_from_csv_bytes(raw_bytes: bytes) -> Dict[str, Any]:

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse CSV: {exc}",
        )

    df.columns = [str(col).strip() for col in df.columns]

    required = {"serial_number", "date"}

    if not required.issubset(set(df.columns)):
        raise HTTPException(
            status_code=400,
            detail=(
                "CSV must contain 'serial_number' and 'date' columns. "
                f"Optional SMART columns: {', '.join(SMART_FEATURES)}"
            ),
        )

    smart_present = [col for col in SMART_FEATURES if col in df.columns]

    if not smart_present:
        raise HTTPException(
            status_code=400,
            detail=(
                "CSV contains no recognized SMART columns. "
                f"Provide at least one of: {', '.join(SMART_FEATURES)}"
            ),
        )

    df["serial_number"] = df["serial_number"].astype(str).str.strip()

    df = df[df["serial_number"] != ""]

    if df.empty:
        raise HTTPException(
            status_code=400,
            detail="CSV contains no data rows.",
        )

    serial_count = df["serial_number"].nunique()

    if serial_count > MAX_SERIALS:
        raise HTTPException(
            status_code=400,
            detail=f"Too many drives in one upload (limit {MAX_SERIALS}).",
        )

    engineered = engineer_latest_rows(df)

    features = _get_feature_list()

    X = engineered.reindex(columns=features).astype("float32")

    evidence_index = _fleet_evidence_index()

    core_present = [c for c in CORE_COUNTERS if c in df.columns]

    try:
        fleet_pathways = component3_service.get_temporal_pathways()
    except HTTPException:
        fleet_pathways = []

    predictions = []

    for position, (_, row) in enumerate(engineered.iterrows()):

        serial = str(row["serial_number"])

        as_of_date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")

        history_rows = int(
            (df["serial_number"] == serial).sum()
        )

        row_df = X.iloc[[position]]

        warnings = []

        if not row["has_sufficient_7d_history"]:
            warnings.append(
                "Less than 7 days of history; short-horizon "
                "features are less reliable."
            )
        if not row["has_sufficient_30d_history"]:
            warnings.append(
                "Less than 30 days of history; 30-day features "
                "are based on a partial window (30+ days recommended)."
            )

        risks = {}

        top_factors_all = []

        for horizon in HORIZONS:

            model = _load_model(horizon)

            probability = float(
                model.predict_proba(row_df)[:, 1][0]
            )

            threshold = _load_threshold(horizon)

            calibrated = _calibrate(horizon, probability)

            risks[f"{horizon}d"] = {
                # Raw model score: used for ranking and the alert decision.
                "risk_probability": probability,
                "risk_percent": round(probability * 100, 3),
                "decision_threshold": threshold,
                "flagged": bool(probability >= threshold),
                # Estimated chance of failure within 30 days (16e).
                "calibrated_probability": calibrated["probability"],
                "calibrated_percent": round(calibrated["probability"] * 100, 2),
                "calibration_method": calibrated["method"],
            }

            top_factors_all.append(
                {
                    "horizon": f"{horizon}d",
                    "top_factors": _top_shap_factors(horizon, row_df),
                }
            )

        primary_top = next(
            (
                entry["top_factors"]
                for entry in top_factors_all
                if entry["horizon"] == "30d"
            ),
            top_factors_all[0]["top_factors"] if top_factors_all else [],
        )

        history = df.loc[
            df["serial_number"] == serial, ["date"] + core_present
        ].copy()
        history["date"] = pd.to_datetime(history["date"], errors="coerce")
        for counter in core_present:
            history[counter] = pd.to_numeric(history[counter], errors="coerce")
        for counter in set(CORE_COUNTERS) - set(core_present):
            history[counter] = np.nan
        history = history.dropna(subset=["date"]).sort_values("date")

        alert = _alert_tier(row, history, risks["30d"])

        if not alert["rule_evaluable"]:
            warnings.append(
                "Fewer than 2 readings in the last 30 days; the Watch "
                "rule cannot detect a counter change."
            )
        if not core_present:
            warnings.append(
                "No reallocated, uncorrectable or pending sector columns "
                "(smart_5_raw, smart_187_raw, smart_197_raw); the Watch "
                "rule cannot be applied."
            )

        local_ranking = _local_factor_ranking(
            30, row_df, evidence_index
        )

        local_explanation = _local_root_cause_explanation(
            serial,
            as_of_date,
            risks,
            local_ranking,
        )

        visual_payload = _build_visual_payload(
            df,
            serial,
            local_ranking,
            fleet_pathways,
            risks,
        )

        predictions.append(
            {
                "serial_number": serial,
                "as_of_date": as_of_date,
                "history_rows": history_rows,
                "sufficient_history": {
                    "7d": bool(row["has_sufficient_7d_history"]),
                    "14d": bool(row["has_sufficient_14d_history"]),
                    "30d": bool(row["has_sufficient_30d_history"]),
                },
                "risks": risks,
                "alert": alert,
                "top_factors_by_horizon": top_factors_all,
                "local_factor_ranking": local_ranking,
                "local_root_cause_explanation": local_explanation,
                "visual_analysis": visual_payload,
                "causal_context": _causal_context(primary_top),
                "warnings": warnings,
                "data_sufficiency": _data_sufficiency(row, history_rows),
            }
        )

    tier_order = {"URGENT": 0, "WATCH": 1, "NONE": 2}
    predictions.sort(
        key=lambda p: (
            tier_order[p["alert"]["tier"]],
            -p["risks"]["30d"]["risk_probability"],
        )
    )

    levels = [p["data_sufficiency"]["level"] for p in predictions]
    sufficiency_summary = {
        level: levels.count(level) for level in SUFFICIENCY_ORDER
    }
    sufficiency_summary["worst"] = min(
        levels, key=SUFFICIENCY_ORDER.get, default="sufficient"
    )
    sufficiency_summary["recommended_days"] = RECOMMENDED_HISTORY_DAYS

    return {
        "predictions": predictions,
        "data_sufficiency_summary": sufficiency_summary,
        "alert_summary": {
            tier: sum(p["alert"]["tier"] == tier for p in predictions)
            for tier in tier_order
        },
        "alert_tiers": {
            "definition": {
                "URGENT": "30-day model risk at or above the deployed threshold.",
                "WATCH": (
                    "Model below threshold, but reallocated, uncorrectable "
                    "or pending sectors changed in the last 30 days."
                ),
                "NONE": "Neither.",
            },
            "expected_performance": _tier_performance(),
            "evaluation": (
                "Measured per drive-month, Sep-Nov 2025, each month scored "
                "by a model not trained on it (16c_recall_tradeoff_30d)."
            ),
        },
        "model_info": {
            "model": "XGBoost reference (09B), early-stopping ablation available separately",
            "features": len(features),
            "smart_columns_recognized": smart_present,
            "thresholds_source": "validation best-F1 (30-day model)",
            "dynamic_scope": (
                "Per-drive dynamic: risk scores, local SHAP, local "
                "factor ranking, local risk-factor narrative."
            ),
            "static_scope": (
                "Fleet-level research evidence (PCMCI pathways, matched "
                "ATT, evidence catalog, figures) is precomputed and reused "
                "read-only; it is never recomputed on upload."
            ),
            "note": (
                "Risk scores come from an out-of-time validated model "
                "(trained Aug-Sep 2025). The raw model score is not a "
                "probability: class weighting inflates it at the top (a raw "
                "0.99 corresponded to about 30% observed failures in "
                "November). The estimated chance shown is calibrated on "
                "October 2025 (16e_calibration_30d); ranking and alerts use "
                "the raw score and are unchanged by calibration."
            ),
        },
    }
