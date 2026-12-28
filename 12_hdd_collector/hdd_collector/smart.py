"""Read SMART data with smartctl and turn it into one row per drive.

The CSV the dashboard accepts uses Backblaze column names (smart_<id>_raw).
ATA/SATA hard disks report those attribute ids directly. NVMe SSDs report a
different health log; only the fields with a clear equivalent are mapped
(power-on hours, power cycles, temperature, data read and written), and the
full NVMe log is kept separately for the Excel export.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Columns of the dashboard upload template, in order (upload_template.csv).
SMART_COLUMNS = [
    "smart_1_raw", "smart_4_raw", "smart_5_raw", "smart_7_raw", "smart_9_raw",
    "smart_12_raw", "smart_187_raw", "smart_188_raw", "smart_192_raw",
    "smart_193_raw", "smart_194_raw", "smart_197_raw", "smart_199_raw",
    "smart_240_raw", "smart_241_raw", "smart_242_raw",
]
SMART_IDS = {int(c.split("_")[1]): c for c in SMART_COLUMNS}

NVME_FIELDS = [
    "critical_warning", "temperature", "available_spare", "percentage_used",
    "data_units_read", "data_units_written", "host_reads", "host_writes",
    "power_cycles", "power_on_hours", "unsafe_shutdowns", "media_errors",
    "num_err_log_entries",
]
# One NVMe data unit is 1,000 blocks of 512 bytes; Backblaze 241/242 count
# 512-byte LBAs, so a data unit is 1,000 LBAs.
NVME_LBAS_PER_DATA_UNIT = 1000

# smartctl exit status bits (man smartctl): bit 0 = bad command line,
# bit 1 = device open failed. Other bits describe the drive, not a failure
# to read it.
EXIT_COMMAND_LINE = 1 << 0
EXIT_OPEN_FAILED = 1 << 1

# The model the dashboard's prediction was trained on.
SUPPORTED_MODEL = "ST12000NM0008"


@dataclass
class DriveReading:
    serial_number: str
    date: str
    model: str = ""
    firmware: str = ""
    protocol: str = ""
    capacity_bytes: int | None = None
    rotation_rpm: int | None = None
    smart_passed: bool | None = None
    smart: dict = field(default_factory=dict)
    nvme: dict = field(default_factory=dict)

    @property
    def model_supported(self) -> bool:
        return SUPPORTED_MODEL in (self.model or "").upper()


class SmartctlNotFound(RuntimeError):
    pass


def find_smartctl() -> str:
    """Bundled copy first, then an installed smartmontools, then PATH."""
    candidates = []
    if os.environ.get("HDDCOLLECTOR_SMARTCTL"):
        candidates.append(Path(os.environ["HDDCOLLECTOR_SMARTCTL"]))
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        candidates.append(Path(bundle) / "smartmontools" / "smartctl.exe")
    candidates.append(Path(sys.executable).parent / "smartmontools" / "smartctl.exe")
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates.append(Path(program_files) / "smartmontools" / "bin" / "smartctl.exe")
    for path in candidates:
        if path.is_file():
            return str(path)
    found = shutil.which("smartctl")
    if found:
        return found
    raise SmartctlNotFound("smartctl was not found. Reinstall HDD Data Collector.")


def run_smartctl(args: list[str], smartctl: str | None = None) -> dict:
    """Run smartctl with JSON output. smartctl sets non-zero exit bits for
    drive conditions too, so the JSON is parsed whatever the exit code."""
    exe = smartctl or find_smartctl()
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    result = subprocess.run(
        [exe, *args, "-j"], capture_output=True, text=True,
        timeout=120, creationflags=flags,
    )
    try:
        return json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return {"smartctl": {"exit_status": result.returncode,
                             "messages": [{"string": result.stderr.strip()}]}}


def scan_devices(smartctl: str | None = None) -> list[dict]:
    data = run_smartctl(["--scan-open"], smartctl)
    return data.get("devices", [])


def _exit_status(data: dict) -> int:
    return int(data.get("smartctl", {}).get("exit_status", 0) or 0)


def _messages(data: dict) -> str:
    msgs = data.get("smartctl", {}).get("messages", []) or []
    return "; ".join(m.get("string", "") for m in msgs if m.get("string"))


def parse_device(data: dict, date: str) -> DriveReading | None:
    """One DriveReading from `smartctl -a -j` output, or None if unreadable."""
    serial = (data.get("serial_number") or "").strip()
    if not serial:
        return None
    device = data.get("device", {}) or {}
    reading = DriveReading(
        serial_number=serial,
        date=date,
        model=(data.get("model_name") or data.get("model_family") or "").strip(),
        firmware=(data.get("firmware_version") or "").strip(),
        protocol=device.get("protocol", "") or "",
        capacity_bytes=(data.get("user_capacity") or {}).get("bytes"),
        rotation_rpm=data.get("rotation_rate") if isinstance(data.get("rotation_rate"), int) else None,
        smart_passed=(data.get("smart_status") or {}).get("passed"),
    )

    table = (data.get("ata_smart_attributes") or {}).get("table") or []
    for attribute in table:
        column = SMART_IDS.get(attribute.get("id"))
        raw = (attribute.get("raw") or {}).get("value")
        if column and raw is not None:
            reading.smart[column] = int(raw)
    # The raw temperature word often packs min/max into its high bytes;
    # smartctl's decoded current temperature is what Backblaze reports.
    current_temp = (data.get("temperature") or {}).get("current")
    if table and current_temp is not None:
        reading.smart["smart_194_raw"] = int(current_temp)

    log = data.get("nvme_smart_health_information_log")
    if log:
        reading.protocol = reading.protocol or "NVMe"
        reading.nvme = {k: log.get(k) for k in NVME_FIELDS if k in log}
        mapping = {
            "smart_9_raw": log.get("power_on_hours"),
            "smart_12_raw": log.get("power_cycles"),
            "smart_194_raw": log.get("temperature"),
        }
        if log.get("data_units_written") is not None:
            mapping["smart_241_raw"] = log["data_units_written"] * NVME_LBAS_PER_DATA_UNIT
        if log.get("data_units_read") is not None:
            mapping["smart_242_raw"] = log["data_units_read"] * NVME_LBAS_PER_DATA_UNIT
        reading.smart.update({k: int(v) for k, v in mapping.items() if v is not None})
    return reading


def collect(date: str, smartctl: str | None = None) -> tuple[list[DriveReading], list[str]]:
    """Read every disk smartctl can open. Returns readings and error notes."""
    exe = smartctl or find_smartctl()
    readings, errors = [], []
    seen = set()
    for device in scan_devices(exe):
        name, dtype = device.get("name"), device.get("type")
        args = ["-a", name] + (["-d", dtype] if dtype else [])
        data = run_smartctl(args, exe)
        status = _exit_status(data)
        reading = parse_device(data, date)
        if reading is None or status & (EXIT_COMMAND_LINE | EXIT_OPEN_FAILED):
            note = _messages(data) or "no SMART data returned"
            if status & EXIT_OPEN_FAILED:
                note += " (run as administrator)"
            errors.append(f"{name}: {note}")
            continue
        if reading.serial_number in seen:  # the same disk listed twice
            continue
        seen.add(reading.serial_number)
        readings.append(reading)
    return readings, errors
