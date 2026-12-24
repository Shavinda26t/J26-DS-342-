"""The history-corrected incident matching (12f) must form valid pairs, and
the published ATT (12g) must follow from those pairs."""

import pandas as pd
import pytest

from conftest import ATT_SUMMARY_FILE, MATCHED_ROOT, TREATMENTS, require


OUTCOME = "failure_within_30d"


@pytest.fixture(scope="module", params=TREATMENTS)
def matched(request):
    treatment = request.param
    path = require(
        MATCHED_ROOT / f"{treatment}_history_corrected_matched.parquet"
    )
    df = pd.read_parquet(path)
    df["serial_number"] = df["serial_number"].astype(str)
    return treatment, df


def test_each_set_is_one_treated_one_control(matched):
    _, df = matched
    roles = df.groupby("match_set_id")["match_role"].agg(sorted)
    bad = roles[roles.map(lambda r: r != ["control", "treated"])]
    assert bad.empty, f"{len(bad)} match sets are not 1 treated + 1 control"


def test_pairs_share_date_and_exact_state(matched):
    _, df = matched
    per_set = df.groupby("match_set_id").agg(
        dates=("date", "nunique"),
        states=("exact_state_key", "nunique"),
    )
    assert (per_set["dates"] == 1).all(), "pair matched across different dates"
    assert (per_set["states"] == 1).all(), "pair matched across different states"


def test_treatment_flags_match_roles(matched):
    treatment, df = matched
    treated = df[df["match_role"] == "treated"]
    control = df[df["match_role"] == "control"]
    assert (treated[treatment] == 1).all()
    assert (control[treatment] == 0).all()


def test_control_is_a_different_drive(matched):
    _, df = matched
    wide = df.pivot(index="match_set_id", columns="match_role", values="serial_number")
    assert (wide["treated"] != wide["control"]).all()


def test_treated_drives_are_not_reused(matched):
    _, df = matched
    treated = df.loc[df["match_role"] == "treated", "serial_number"]
    assert treated.is_unique


def test_published_att_follows_from_pairs(matched):
    treatment, df = matched
    summary = pd.read_csv(require(ATT_SUMMARY_FILE)).set_index("treatment")
    row = summary.loc[treatment]

    wide = df.pivot(index="match_set_id", columns="match_role", values=OUTCOME)

    assert len(wide) == row["matched_pairs"]
    assert wide["treated"].sum() == row["treated_events"]
    assert wide["control"].sum() == row["control_events"]

    att = wide["treated"].mean() - wide["control"].mean()
    assert att == pytest.approx(row["att_risk_difference"], abs=1e-12)
