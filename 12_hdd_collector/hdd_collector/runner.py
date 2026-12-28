"""One collection run: read all disks for today and save them."""

from __future__ import annotations

import logging
from datetime import date
from logging.handlers import RotatingFileHandler

from . import smart, store

log = logging.getLogger("hdd_collector")


def setup_logging() -> None:
    if log.handlers:
        return
    handler = RotatingFileHandler(
        store.data_dir() / "collector.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def collect_today(day: str | None = None) -> dict:
    setup_logging()
    day = day or date.today().isoformat()
    readings, errors = smart.collect(day)
    store.save(readings, errors)
    log.info("collected %s: %d drive(s) %s", day, len(readings),
             ", ".join(f"{r.model} {r.serial_number}" for r in readings))
    for note in errors:
        log.warning("not read: %s", note)
    return {"date": day, "drives": len(readings), "errors": errors}
