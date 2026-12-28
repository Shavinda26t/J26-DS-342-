"""Parsing, storage and export, using recorded smartctl JSON."""

import csv
import json
from pathlib import Path

import pytest

from hdd_collector import export, smart, store

FIXTURES = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[2]


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("HDDCOLLECTOR_DATA", str(tmp_path / "data"))


# ---------------------------------------------------------------- parsing

def test_ata_drive_maps_backblaze_columns():
    r = smart.parse_device(load("ata_seagate.json"), "2026-12-28")
    assert r.serial_number == "ZHZ0TEST"
    assert r.model_supported
    assert r.smart["smart_5_raw"] == 16
    assert r.smart["smart_187_raw"] == 2
    assert r.smart["smart_197_raw"] == 0
    assert r.smart["smart_9_raw"] == 41235
    # Packed raw temperature is replaced by the decoded current value.
    assert r.smart["smart_194_raw"] == 34
    # Attributes outside the upload template are dropped.
    assert set(r.smart) <= set(smart.SMART_COLUMNS)
    assert "smart_3_raw" not in r.smart


def test_nvme_drive_maps_only_clear_equivalents():
    r = smart.parse_device(load("nvme_samsung.json"), "2026-12-28")
    assert r.protocol == "NVMe"
    assert not r.model_supported
    assert r.smart == {
        "smart_9_raw": 4310,
        "smart_12_raw": 1520,
        "smart_194_raw": 41,
        "smart_241_raw": 18234567 * 1000,
        "smart_242_raw": 21456789 * 1000,
    }
    assert r.nvme["media_errors"] == 0
    assert r.nvme["percentage_used"] == 3


def test_unreadable_device_returns_none():
    assert smart.parse_device(load("open_failed.json"), "2026-12-28") is None


def test_collect_reads_every_disk_and_reports_failures(monkeypatch):
    replies = {
        "--scan-open": load("scan.json"),
        "/dev/sda": load("nvme_samsung.json"),
        "/dev/sdb": load("ata_seagate.json"),
        "/dev/sdc": load("open_failed.json"),
    }

    def fake_run(args, exe=None):
        key = "--scan-open" if args[0] == "--scan-open" else args[1]
        return replies[key]

    monkeypatch.setattr(smart, "run_smartctl", fake_run)
    readings, errors = smart.collect("2026-12-28", smartctl="smartctl.exe")
    assert sorted(r.serial_number for r in readings) == ["S64ANS0TEST", "ZHZ0TEST"]
    assert len(errors) == 1 and "/dev/sdc" in errors[0] and "administrator" in errors[0]


# ---------------------------------------------------------------- storage

def readings_for(day):
    return [smart.parse_device(load("ata_seagate.json"), day),
            smart.parse_device(load("nvme_samsung.json"), day)]


def test_one_row_per_drive_per_day():
    store.save(readings_for("2026-12-01"), [])
    store.save(readings_for("2026-12-01"), [])  # second run the same day
    store.save(readings_for("2026-12-02"), ["/dev/sdc: access denied"])
    rows = store.history()
    assert len(rows) == 4
    drives = {d["serial_number"]: d for d in store.summary()}
    assert drives["ZHZ0TEST"]["days"] == 2
    assert drives["ZHZ0TEST"]["first_day"] == "2026-12-01"
    assert drives["ZHZ0TEST"]["last_day"] == "2026-12-02"
    assert store.last_run()["errors"] == ["/dev/sdc: access denied"]


def test_same_day_run_replaces_values():
    first = readings_for("2026-12-01")
    store.save(first, [])
    later = readings_for("2026-12-01")
    later[0].smart["smart_5_raw"] = 24
    store.save(later, [])
    ata = [r for r in store.history() if r["serial_number"] == "ZHZ0TEST"]
    assert len(ata) == 1 and ata[0]["smart"]["smart_5_raw"] == 24


# ---------------------------------------------------------------- export

def test_csv_header_matches_the_dashboard_upload_template(tmp_path):
    template = (REPO_ROOT / "upload_template.csv").read_text().splitlines()[0].split(",")
    assert export.CSV_COLUMNS == template

    for day in ("2026-12-01", "2026-12-02"):
        store.save(readings_for(day), [])
    out = tmp_path / "out.csv"
    assert export.export_csv(store.history(), out) == 4
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == template
    nvme = [r for r in rows if r["serial_number"] == "S64ANS0TEST"][0]
    assert nvme["smart_5_raw"] == ""        # NVMe has no reallocated-sector count
    assert nvme["smart_9_raw"] == "4310"


def test_xlsx_has_data_nvme_and_about_sheets(tmp_path):
    from openpyxl import load_workbook

    for day in ("2026-12-01", "2026-12-02", "2026-12-03"):
        store.save(readings_for(day), [])
    out = tmp_path / "out.xlsx"
    export.export_xlsx(store.history(), store.summary(), out)
    wb = load_workbook(out)
    assert wb.sheetnames == ["SMART data", "NVMe health", "About"]
    data = wb["SMART data"]
    header = [c.value for c in data[1]]
    assert header[: len(export.CSV_COLUMNS)] == export.CSV_COLUMNS
    assert data.max_row == 1 + 6
    assert wb["NVMe health"].max_row == 1 + 3
