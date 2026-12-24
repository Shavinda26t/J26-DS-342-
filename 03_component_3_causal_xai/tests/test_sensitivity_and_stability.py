"""The E-value sensitivity (16a) must agree with the matched pairs and with
its own formula, and the SHAP stability summary (16b) must be well formed."""

import json
import math

import pandas as pd
import pytest

from conftest import ATT_SUMMARY_FILE, COMPONENT_ROOT, TREATMENTS, require


SENSITIVITY_FILE = (
    COMPONENT_ROOT / "results" / "causal_effect" / "sensitivity"
    / "matched_att_sensitivity_summary.json"
)

STABILITY_FILE = (
    COMPONENT_ROOT / "results" / "shap" / "30d" / "stability"
    / "shap_stability_summary.json"
)


def e_value(rr):
    rr = 1 / rr if rr < 1 else rr
    return rr + math.sqrt(rr * (rr - 1))


@pytest.fixture(scope="module")
def sensitivity():
    with open(require(SENSITIVITY_FILE)) as f:
        data = json.load(f)
    return {t["treatment"]: t for t in data["treatments"]}


def test_every_treatment_is_reported(sensitivity):
    assert set(sensitivity) == set(TREATMENTS)


def test_ci_e_value_follows_lower_limit(sensitivity):
    for name, t in sensitivity.items():
        low = t["paired_odds_ratio_ci95_low"]
        if low <= 1:
            assert t["e_value_ci_lower"] == 1.0, name
        else:
            assert t["e_value_ci_lower"] == pytest.approx(e_value(low), rel=1e-3), name


def test_point_e_value_is_at_least_ci_e_value(sensitivity):
    for name, t in sensitivity.items():
        assert t["e_value_point"] >= t["e_value_ci_lower"], name
        assert t["e_value_ci_lower"] >= t["e_value_ci_lower_conservative_sqrt"], name


def test_rare_outcome_assumption(sensitivity):
    for name, t in sensitivity.items():
        assert t["outcome_risk_in_matched_sample"] < 0.15, name
        assert t["rare_outcome_assumption_holds"] is True, name


def test_post_matching_balance(sensitivity):
    for name, t in sensitivity.items():
        assert t["covariates_abs_smd_above_0_1_after"] == 0, name
        assert t["max_abs_smd_after"] < 0.1, name


def test_counts_agree_with_att_summary(sensitivity):
    att = pd.read_csv(require(ATT_SUMMARY_FILE)).set_index("treatment")
    for name, t in sensitivity.items():
        row = att.loc[name]
        assert t["matched_pairs"] == row["matched_pairs"]
        assert t["n10_treated_only_failure"] == row["n10_treated_only_failure"]
        assert t["n01_control_only_failure"] == row["n01_control_only_failure"]


def test_stability_summary_is_well_formed():
    with open(require(STABILITY_FILE)) as f:
        data = json.load(f)
    assert data["horizon_days"] == 30
    assert set(data["cross_model"]) == {"seed", "window"}
    for group, names in data["comparison_groups"].items():
        # every group is anchored on the deployed model
        assert names[0].startswith("deployed"), group
        assert len(names) >= 3, group
        for level in ["feature_level", "factor_level"]:
            stats = data["cross_model"][group][level]
            assert -1 <= stats["global_spearman_min"] <= stats["global_spearman_median"] <= 1
            # identical models would mean a duplicate slipped into the group
            assert stats["global_spearman_min"] < 0.9999, (group, level)
    for row in data["day_to_day"]["summary"]:
        assert 0 <= row["top1_same_median_over_drives"] <= 1
        assert 0 <= row["top5_jaccard_median_over_drives"] <= 1
