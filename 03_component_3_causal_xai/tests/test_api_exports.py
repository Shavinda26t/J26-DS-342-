"""The exported payloads (13i) must keep the fields the backend and frontend
read, and their headline numbers must agree with each other."""

import json

import pandas as pd
import pytest

from conftest import ATT_SUMMARY_FILE, EXPORT_ROOT, require


# Classification values the frontend knows how to label
# (06_frontend/src/utils/formatters.js).
KNOWN_CLASSIFICATIONS = {
    "HIGH_PRIORITY_ROOT_CAUSE_CANDIDATE",
    "SUPPORTING_DEGRADATION_FACTOR",
    "EXPLORATORY_ROOT_CAUSE_CANDIDATE",
    "PREDICTIVE_TEMPORAL_CONTEXT",
    "PREDICTIVE_SIGNAL_REQUIRES_SEMANTIC_REVIEW",
    "PREDICTIVE_ONLY",
}

CASE_TYPES = ["tp", "fp", "fn", "tn"]


def load(name):
    with open(require(EXPORT_ROOT / name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def dashboard():
    return load("component3_dashboard_payload.json")


@pytest.fixture(scope="module")
def api_payload():
    return load("component3_api_payload.json")


def test_dashboard_has_sections_backend_reads(dashboard):
    # 05_backend/app/services/component3_service.py
    for key in [
        "summary",
        "root_cause_candidates",
        "temporal_pathways",
        "matched_failure_risk_evidence",
        "representative_cases",
        "interpretation_warning",
    ]:
        assert key in dashboard, key


def test_api_payload_has_factor_catalog(api_payload):
    catalog = api_payload["factor_evidence_catalog"]
    assert catalog
    for factor in catalog:
        assert factor["factor_id"] and factor["factor_name"]
    ids = [f["factor_id"] for f in catalog]
    assert len(ids) == len(set(ids)), "duplicate factor_id in catalog"


def test_summary_fields(dashboard):
    summary = dashboard["summary"]
    for key in [
        "canonical_factor_count",
        "high_priority_root_cause_candidates",
        "primary_root_cause_candidate",
    ]:
        assert key in summary, key


def test_candidates_use_known_classifications(dashboard):
    candidates = dashboard["root_cause_candidates"]
    assert candidates
    for candidate in candidates:
        assert candidate["factor_name"]
        assert candidate["classification"] in KNOWN_CLASSIFICATIONS


def test_summary_agrees_with_candidates(dashboard, api_payload):
    summary = dashboard["summary"]
    high = [
        c for c in dashboard["root_cause_candidates"]
        if c["classification"] == "HIGH_PRIORITY_ROOT_CAUSE_CANDIDATE"
    ]
    assert summary["high_priority_root_cause_candidates"] == len(high)
    if len(high) == 1:
        assert summary["primary_root_cause_candidate"] == high[0]["factor_name"]
    assert summary["canonical_factor_count"] == len(
        api_payload["factor_evidence_catalog"]
    )


def test_pathways_have_endpoints_and_lag(dashboard):
    for pathway in dashboard["temporal_pathways"]:
        assert pathway["source_factor_name"]
        assert pathway["target_factor_name"]
        assert pathway["source_factor_id"] != pathway["target_factor_id"]
        # modal_lag_days is a pair-level statistic and is null for links
        # that are stable only at exact lags; strongest_lag_days is always set.
        assert 1 <= pathway["strongest_lag_days"] <= 7


def test_reported_lag_has_a_consistent_direction(dashboard):
    # A lag whose sign flips between PCMCI seeds has no stable direction, so
    # it may be reported only when the pair has no sign-consistent lag.
    for pathway in dashboard["temporal_pathways"]:
        stable = [int(x) for x in str(pathway["stable_lags_days"]).split(";")]
        assert int(pathway["strongest_lag_days"]) in stable
        if pathway["strongest_lag_rule"] == "LARGEST_MAGNITUDE_AMONG_SIGN_CONSISTENT_LAGS":
            assert pathway["strongest_sign_consistency"] == 1.0
        else:
            assert pathway["strongest_lag_rule"] == "LARGEST_MAGNITUDE_NO_SIGN_CONSISTENT_LAG"
            assert pathway["minimum_sign_consistency_across_stable_lags"] < 1.0


def test_matched_evidence_agrees_with_att_summary(dashboard):
    summary = pd.read_csv(require(ATT_SUMMARY_FILE))
    published = {
        int(r.matched_pairs): r for r in summary.itertuples()
    }
    for item in dashboard["matched_failure_risk_evidence"]:
        row = published.get(int(item["matched_pairs"]))
        assert row is not None, f"no ATT row with {item['matched_pairs']} pairs"
        assert item["treated_failures"] == row.treated_events
        assert item["control_failures"] == row.control_events
        assert item["risk_difference_pp"] == pytest.approx(
            row.att_risk_difference_percentage_points, abs=0.01
        )


@pytest.mark.parametrize("case_type", CASE_TYPES)
def test_representative_case_files(case_type):
    case = load(f"representative_cases/{case_type}_dashboard_payload.json")
    assert case["case_type"].lower() == case_type
    assert case["hdd"]["serial_number"]
    prediction = case["prediction"]
    assert 0.0 <= prediction["failure_probability"] <= 1.0
    predicted = prediction["failure_probability"] >= prediction["threshold"]
    assert int(predicted) == prediction["predicted_label"]
    # TP/FP are predicted positive; TP/FN are actually positive.
    assert prediction["predicted_label"] == int(case_type in ("tp", "fp"))
    assert prediction["actual_label"] == int(case_type in ("tp", "fn"))
