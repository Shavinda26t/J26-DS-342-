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


TRADEOFF_DIR = COMPONENT_ROOT / "results" / "reference_model" / "recall_tradeoff"
DEPLOYED_METADATA = (
    COMPONENT_ROOT / "models" / "reference_model" / "30d" / "metadata.json"
)


@pytest.fixture(scope="module")
def tradeoff():
    with open(require(TRADEOFF_DIR / "recall_tradeoff_summary.json")) as f:
        return json.load(f)


def test_tradeoff_uses_deployed_threshold(tradeoff):
    with open(require(DEPLOYED_METADATA)) as f:
        deployed = json.load(f)["selected_threshold"]
    assert tradeoff["deployed_threshold"] == pytest.approx(deployed, abs=1e-4)


def test_no_approach_beats_the_silent_failure_ceiling(tradeoff):
    """Every approach in 16c flags drives from SMART counters or a model of
    them; the rule-based ceiling must bound the rule and hybrid recall, and
    the silent-failure counts must add up."""
    for silent in tradeoff["silent_failures"]:
        n = silent["failing_drive_months"]
        assert silent["model_missed"] == (
            silent["model_missed_with_counter_change"]
            + silent["model_missed_silent"]
        )
        assert silent["max_recall_from_core_counters"] == pytest.approx(
            1 - silent["silent_no_core_counter_change"] / n, abs=1e-3
        )
        approaches = tradeoff["settings"][silent["setting"]]
        for name, row in approaches.items():
            assert row["failing_drive_months"] == n
            assert row["recall"] == pytest.approx(row["caught"] / n, abs=1e-3)
            assert row["recall_ci95_low"] <= row["recall"] <= row["recall_ci95_high"]
            if not name.startswith("model"):
                assert row["recall"] <= silent["max_recall_from_core_counters"] + 1e-9


def test_model_recall_rises_as_threshold_falls():
    table = pd.read_csv(require(TRADEOFF_DIR / "recall_tradeoff.csv"))
    for _, group in table[table["kind"] == "model"].groupby("setting"):
        ordered = group.sort_values("threshold", ascending=False)
        assert ordered["recall"].is_monotonic_increasing
        assert ordered["false_alarm_rate"].is_monotonic_increasing


def test_two_tier_alerting_matches_the_tradeoff(tradeoff):
    """URGENT is the model at its deployed threshold; URGENT + WATCH is the
    30-day rule (every model catch is also a rule catch); NONE is the
    silent-failure share. The dashboard serves these per-tier numbers."""
    tiers = tradeoff["two_tier"]["tiers"]
    silent = {s["setting"]: s for s in tradeoff["silent_failures"]}
    for setting, approaches in tradeoff["settings"].items():
        rows = {t["tier"]: t for t in tiers if t["setting"] == setting}
        assert set(rows) == {"URGENT", "WATCH", "NONE"}
        model = approaches["model @ deployed threshold"]
        hybrid = approaches["hybrid: model @ deployed OR rule 30d"]
        assert rows["URGENT"]["failing_drive_months"] == model["caught"]
        assert (rows["URGENT"]["failing_drive_months"]
                + rows["WATCH"]["failing_drive_months"]) == hybrid["caught"]
        assert (rows["NONE"]["failing_drive_months"]
                == silent[setting]["silent_no_core_counter_change"])
        assert sum(r["share_of_failing_drives"] for r in rows.values()) == (
            pytest.approx(1, abs=1e-3))
        assert rows["URGENT"]["precision"] > rows["WATCH"]["precision"] > rows["NONE"]["precision"]


CALIBRATION_FILE = (
    COMPONENT_ROOT / "results" / "reference_model" / "calibration"
    / "calibration_summary.json"
)


def test_selected_calibration_improves_on_raw_scores():
    with open(require(CALIBRATION_FILE)) as f:
        summary = json.load(f)
    methods = {m["method"]: m for m in summary["methods"]}
    chosen = methods[summary["selected_method"]]
    assert summary["selected_method"] != "raw"
    assert chosen["brier"] < methods["raw"]["brier"]
    assert chosen["ece"] < methods["raw"]["ece"]
    # Flagged drives: calibrated mean close to the observed rate, raw far off.
    observed = chosen["observed_rate_when_flagged"]
    assert abs(chosen["mean_predicted_when_flagged"] - observed) < 0.05
    assert methods["raw"]["mean_predicted_when_flagged"] > observed + 0.15


PLACEBO_FILE = (
    COMPONENT_ROOT / "results" / "causal_effect" / "placebo_dose_response"
    / "placebo_dose_response_summary.json"
)


@pytest.fixture(scope="module")
def placebo():
    with open(require(PLACEBO_FILE), encoding="utf-8") as f:
        return json.load(f)


def test_placebo_rematching_reproduces_12f(placebo):
    assert set(placebo["treatments"]) == set(TREATMENTS)
    for name, t in placebo["treatments"].items():
        assert t["reproduces_12f_pairs"] is True, name


def test_placebo_effects_centre_on_zero(placebo):
    for name, t in placebo["treatments"].items():
        p = t["placebo"]
        assert p["replicates"] == placebo["n_placebo"], name
        assert abs(p["mean_att"]) < 0.01, name
        assert p["att_2_5"] <= 0 <= p["att_97_5"], name
        # The test of the design should not reject more often than nominal.
        assert p["share_mcnemar_p_below_0_05"] <= 0.05, name


def test_uncorrectable_effect_lies_outside_every_placebo_run(placebo):
    t = placebo["treatments"]["treat_uncorrectable"]
    assert t["real"]["att"] > t["placebo"]["max_att"]
    assert t["real"]["ci_lower"] > t["placebo"]["att_97_5"]


def test_dose_bins_partition_the_matched_pairs(placebo):
    for name, t in placebo["treatments"].items():
        bins = t["dose_response"]
        assert sum(b["pairs"] for b in bins) == t["real"]["pairs"], name
        assert sum(b["treated_failures"] for b in bins) == t["real"]["treated_failures"], name
        assert sum(b["control_failures"] for b in bins) == t["real"]["control_failures"], name


def test_uncorrectable_dose_response_rises(placebo):
    t = placebo["treatments"]["treat_uncorrectable"]
    att = [b["att"] for b in t["dose_response"]]
    assert att == sorted(att)
    assert t["dose_trend_p_one_sided"] < 0.05


def test_negative_control_shows_no_effect(placebo):
    nc = placebo["negative_control"]
    assert nc["pairs"] >= 50
    assert nc["ci_lower"] <= 0 <= nc["ci_upper"]
    assert nc["mcnemar_p"] > 0.05
