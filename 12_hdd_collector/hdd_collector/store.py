"""Local history: one row per drive per day in a SQLite file."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from . import APP_NAME
from .smart import DriveReading


def data_dir() -> Path:
    """C:\\ProgramData\\HDDCollector, or HDDCOLLECTOR_DATA for tests."""
    root = os.environ.get("HDDCOLLECTOR_DATA")
    if root:
        path = Path(root)
    else:
        path = Path(os.environ.get("ProgramData", r"C:\ProgramData")) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return data_dir() / "smart_history.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    serial_number  TEXT NOT NULL,
    date           TEXT NOT NULL,
    collected_at   TEXT NOT NULL,
    model          TEXT,
    firmware       TEXT,
    protocol       TEXT,
    capacity_bytes INTEGER,
    rotation_rpm   INTEGER,
    smart_passed   INTEGER,
    smart_json     TEXT NOT NULL,
    nvme_json      TEXT NOT NULL,
    PRIMARY KEY (serial_number, date)
);
CREATE TABLE IF NOT EXISTS runs (
    collected_at TEXT NOT NULL,
    drives       INTEGER NOT NULL,
    errors       TEXT NOT NULL
);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or db_path())
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def save(readings: list[DriveReading], errors: list[str], path: Path | None = None) -> None:
    """Upsert today's readings: a later run on the same day replaces the row."""
    now = datetime.now().isoformat(timespec="seconds")
    with closing(connect(path)) as conn, conn:
        conn.executemany(
            """INSERT INTO readings VALUES (?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(serial_number, date) DO UPDATE SET
                 collected_at=excluded.collected_at, model=excluded.model,
                 firmware=excluded.firmware, protocol=excluded.protocol,
                 capacity_bytes=excluded.capacity_bytes,
                 rotation_rpm=excluded.rotation_rpm,
                 smart_passed=excluded.smart_passed,
                 smart_json=excluded.smart_json, nvme_json=excluded.nvme_json""",
            [
                (r.serial_number, r.date, now, r.model, r.firmware, r.protocol,
                 r.capacity_bytes, r.rotation_rpm,
                 None if r.smart_passed is None else int(r.smart_passed),
                 json.dumps(r.smart), json.dumps(r.nvme))
                for r in readings
            ],
        )
        conn.execute("INSERT INTO runs VALUES (?,?,?)", (now, len(readings), json.dumps(errors)))


def history(path: Path | None = None) -> list[dict]:
    """All readings, oldest first, with the SMART values flattened."""
    with closing(connect(path)) as conn:
        rows = conn.execute(
            "SELECT * FROM readings ORDER BY serial_number, date"
        ).fetchall()
    out = []
    for row in rows:
        item = dict(row)
        item["smart"] = json.loads(item.pop("smart_json"))
        item["nvme"] = json.loads(item.pop("nvme_json"))
        out.append(item)
    return out


def summary(path: Path | None = None) -> list[dict]:
    """Per drive: days collected, first and last day, latest identity."""
    with closing(connect(path)) as conn:
        rows = conn.execute(
            """SELECT serial_number, COUNT(*) AS days, MIN(date) AS first_day,
                      MAX(date) AS last_day,
                      (SELECT model FROM readings r2 WHERE r2.serial_number = r.serial_number
                       ORDER BY date DESC LIMIT 1) AS model,
                      (SELECT protocol FROM readings r2 WHERE r2.serial_number = r.serial_number
                       ORDER BY date DESC LIMIT 1) AS protocol
               FROM readings r GROUP BY serial_number ORDER BY serial_number"""
        ).fetchall()
    return [dict(r) for r in rows]


def last_run(path: Path | None = None) -> dict | None:
    with closing(connect(path)) as conn:
        row = conn.execute(
            "SELECT * FROM runs ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    item = dict(row)
    item["errors"] = json.loads(item["errors"])
    return item
