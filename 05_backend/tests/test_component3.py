from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_component3_health():
    response = client.get("/api/component3/health")
    assert response.status_code == 200
    data = response.json()
    assert data["component_id"] == "C3"
    assert data["status"] == "ok"
    assert data["api_payload_available"] is True
    assert data["dashboard_payload_available"] is True

def test_component3_summary():
    response = client.get("/api/component3/summary")
    assert response.status_code == 200
    data = response.json()
    assert data["canonical_factor_count"] == 16
    assert data["primary_root_cause_candidate"] == "Reported Uncorrectable Errors"

def test_component3_dashboard():
    response = client.get("/api/component3/dashboard")
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert "root_cause_candidates" in data

def test_component3_factors():
    response = client.get("/api/component3/factors")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) > 0

def test_component3_factor_by_id():
    # Test valid lookup (case-insensitive)
    response = client.get("/api/component3/factors/REPORTED_UNCORRECTABLE")
    assert response.status_code == 200
    data = response.json()
    assert data["factor_id"] == "REPORTED_UNCORRECTABLE"

    response_lower = client.get("/api/component3/factors/reported_uncorrectable")
    assert response_lower.status_code == 200
    assert response_lower.json()["factor_id"] == "REPORTED_UNCORRECTABLE"

    # Test invalid lookup
    invalid_response = client.get("/api/component3/factors/NON_EXISTENT_FACTOR")
    assert invalid_response.status_code == 404

def test_component3_leading_indicators():
    response = client.get("/api/component3/leading-indicators")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) >= 1
    factor_names = [rc["factor_name"] for rc in data]
    assert "Reported Uncorrectable Errors" in factor_names

def test_component3_legacy_root_cause_endpoints_are_gone():
    assert client.get("/api/component3/root-causes").status_code == 404
    assert client.post(
        "/api/component3/root-cause", json={"serial_number": "X"}
    ).status_code in (404, 405)
    assert client.post(
        "/api/component3/explain", json={"serial_number": "X"}
    ).status_code in (404, 405)


def test_component3_temporal_pathways():
    response = client.get("/api/component3/temporal-pathways")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_component3_matched_effects():
    response = client.get("/api/component3/matched-effects")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)

def test_component3_cases():
    response = client.get("/api/component3/cases")
    assert response.status_code == 200
    data = response.json()
    assert "cases" in data
    assert "TP" in data["cases"]

def test_component3_case_by_type():
    # Valid case types (case-insensitive)
    for c_type in ["TP", "fp", "FN", "tn"]:
        res = client.get(f"/api/component3/cases/{c_type}")
        assert res.status_code == 200
        assert "case_type" in res.json()

    # Invalid case type
    res_inv = client.get("/api/component3/cases/INVALID_TYPE")
    assert res_inv.status_code == 400

def test_component3_figures_metadata():
    response = client.get("/api/component3/figures")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 5

def test_component3_figure_delivery():
    # Test valid figure
    response = client.get("/api/component3/figures/integrated-evidence")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"

    # Test invalid figure key
    invalid_response = client.get("/api/component3/figures/invalid-figure-key")
    assert invalid_response.status_code == 400


# ----------------------------------------------------------
# Two-tier alerting on CSV upload
# ----------------------------------------------------------

import io

import pandas as pd

from app.services import component3_prediction as c3p


def _history(serial, days=35, reallocated=None):
    dates = pd.date_range("2025-10-01", periods=days, freq="D")
    frame = pd.DataFrame({
        "serial_number": serial,
        "date": dates.strftime("%Y-%m-%d"),
        "smart_5_raw": reallocated if reallocated is not None else [0] * days,
        "smart_187_raw": 0,
        "smart_197_raw": 0,
        "smart_9_raw": range(20000, 20000 + 24 * days, 24),
        "smart_194_raw": 30,
    })
    return frame


def _latest(frame):
    engineered = c3p.engineer_latest_rows(frame)
    history = frame.copy()
    history["date"] = pd.to_datetime(history["date"])
    return engineered.iloc[0], history


def _risk(flagged):
    return {"risk_probability": 0.5 if flagged else 0.001,
            "risk_percent": 50.0 if flagged else 0.1,
            "decision_threshold": 0.1358, "flagged": flagged}


def test_alert_tier_none_when_counters_flat():
    row, history = _latest(_history("FLAT"))
    alert = c3p._alert_tier(row, history, _risk(False))
    assert alert["tier"] == "NONE"
    assert alert["changed_counters"] == []


def test_alert_tier_watch_when_counter_changes_below_threshold():
    reallocated = [0] * 30 + [8, 8, 16, 16, 24]
    row, history = _latest(_history("RISING", reallocated=reallocated))
    alert = c3p._alert_tier(row, history, _risk(False))
    assert alert["tier"] == "WATCH"
    change = alert["changed_counters"][0]
    assert change["feature"] == "smart_5_raw"
    assert change["latest_value"] == 24
    assert change["last_change_date"] == "2025-11-04"


def test_alert_tier_ignores_changes_older_than_30_days():
    reallocated = [0, 0, 8] + [8] * 32  # changed on day 3, flat for 32 days
    row, history = _latest(_history("OLD", reallocated=reallocated))
    assert c3p._alert_tier(row, history, _risk(False))["tier"] == "NONE"


def test_alert_tier_urgent_when_model_flags():
    row, history = _latest(_history("FLAT"))
    assert c3p._alert_tier(row, history, _risk(True))["tier"] == "URGENT"


def test_predict_returns_alert_tiers_sorted_by_urgency():
    frame = pd.concat([
        _history("FLAT"),
        _history("RISING", reallocated=[0] * 30 + [8, 8, 16, 16, 24]),
    ])
    response = client.post(
        "/api/component3/predict",
        files={"file": ("drives.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()
    tiers = {p["serial_number"]: p["alert"]["tier"] for p in data["predictions"]}
    assert tiers["FLAT"] in {"NONE", "URGENT"}
    assert tiers["RISING"] in {"WATCH", "URGENT"}
    order = {"URGENT": 0, "WATCH": 1, "NONE": 2}
    ranks = [order[p["alert"]["tier"]] for p in data["predictions"]]
    assert ranks == sorted(ranks)
    assert sum(data["alert_summary"].values()) == 2
    assert set(data["alert_tiers"]["definition"]) == {"URGENT", "WATCH", "NONE"}


# ----------------------------------------------------------
# Calibrated chance of failure (16e_calibration_30d)
# ----------------------------------------------------------

def test_calibration_is_monotone_and_not_inflated():
    scores = [0.0, 1e-4, 1e-3, 0.01, 0.05, 0.1358, 0.3, 0.5, 0.9, 0.999, 1.0]
    values = [c3p._calibrate(30, s)["probability"] for s in scores]
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert c3p._calibrate(30, 0.999)["method"] == "isotonic"
    # In November, raw scores above 0.4 failed at 27-39%; the calibrated
    # chance must not read like the raw 99.9%.
    assert values[-2] < 0.6


def test_predict_returns_calibrated_chance():
    frame = _history("FLAT")
    response = client.post(
        "/api/component3/predict",
        files={"file": ("drive.csv", frame.to_csv(index=False), "text/csv")},
    )
    risk = response.json()["predictions"][0]["risks"]["30d"]
    assert 0 <= risk["calibrated_probability"] <= 1
    assert risk["calibration_method"] == "isotonic"
    assert risk["flagged"] == (risk["risk_probability"] >= risk["decision_threshold"])


# ----------------------------------------------------------
# Data sufficiency (short uploads must be flagged)
# ----------------------------------------------------------

def _upload(frame):
    response = client.post(
        "/api/component3/predict",
        files={"file": ("drives.csv", frame.to_csv(index=False), "text/csv")},
    )
    assert response.status_code == 200
    return response.json()


def test_one_day_upload_is_insufficient():
    data = _upload(_history("ONEDAY").tail(1))
    suff = data["predictions"][0]["data_sufficiency"]
    assert suff["level"] == "insufficient"
    assert suff["days_in_last_30"] == 1
    assert data["data_sufficiency_summary"]["worst"] == "insufficient"
    assert data["data_sufficiency_summary"]["insufficient"] == 1


def test_two_week_upload_is_limited_and_full_month_is_sufficient():
    full = _history("FULL")
    short = _history("SHORT").tail(14)
    data = _upload(pd.concat([full, short]))
    levels = {p["serial_number"]: p["data_sufficiency"]["level"] for p in data["predictions"]}
    assert levels == {"FULL": "sufficient", "SHORT": "limited"}
    summary = data["data_sufficiency_summary"]
    assert summary["worst"] == "limited"
    assert (summary["sufficient"], summary["limited"], summary["insufficient"]) == (1, 1, 0)
