"""Export the collected history as a dashboard CSV and an Excel workbook."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from . import TARGET_DAYS, __version__
from .smart import NVME_FIELDS, SMART_COLUMNS, SUPPORTED_MODEL

# Exactly the dashboard upload template header (upload_template.csv).
CSV_COLUMNS = ["serial_number", "date"] + SMART_COLUMNS


def _cell(value):
    return "" if value is None else value


def export_csv(rows: list[dict], path: Path) -> int:
    """Write the upload CSV. Attributes a drive does not report stay empty."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for row in rows:
            smart = row["smart"]
            writer.writerow(
                [row["serial_number"], row["date"]]
                + [_cell(smart.get(c)) for c in SMART_COLUMNS]
            )
    return len(rows)


def export_xlsx(rows: list[dict], drives: list[dict], path: Path) -> int:
    """Workbook: SMART data (upload columns + drive details), NVMe health
    if any NVMe drive was read, and an About sheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    header_font = Font(name="Arial", bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="2370CD")
    body_font = Font(name="Arial", size=10)

    def write_sheet(ws, header, data_rows, widths=None):
        ws.append(header)
        for cell in ws[1]:
            cell.font, cell.fill = header_font, header_fill
            cell.alignment = Alignment(vertical="center")
        for values in data_rows:
            ws.append(values)
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = body_font
        ws.freeze_panes = "C2"
        for i, name in enumerate(header, 1):
            width = (widths or {}).get(name, max(12, min(len(name) + 2, 24)))
            ws.column_dimensions[get_column_letter(i)].width = width
        if data_rows:
            ws.auto_filter.ref = ws.dimensions

    wb = Workbook()
    ws = wb.active
    ws.title = "SMART data"
    extra = ["model", "protocol", "capacity_gb", "smart_passed"]
    write_sheet(
        ws, CSV_COLUMNS + extra,
        [
            [r["serial_number"], r["date"]]
            + [r["smart"].get(c) for c in SMART_COLUMNS]
            + [r.get("model"), r.get("protocol"),
               round(r["capacity_bytes"] / 1e9, 1) if r.get("capacity_bytes") else None,
               None if r.get("smart_passed") is None else bool(r["smart_passed"])]
            for r in rows
        ],
        widths={"serial_number": 22, "date": 12, "model": 26},
    )

    nvme_rows = [r for r in rows if r.get("nvme")]
    if nvme_rows:
        write_sheet(
            wb.create_sheet("NVMe health"),
            ["serial_number", "date"] + NVME_FIELDS,
            [[r["serial_number"], r["date"]] + [r["nvme"].get(k) for k in NVME_FIELDS]
             for r in nvme_rows],
            widths={"serial_number": 22, "date": 12},
        )

    about = wb.create_sheet("About")
    lines = [
        ("HDD Data Collector export", None),
        ("Exported", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Collector version", __version__),
        ("Rows", len(rows)),
        ("Drives", len(drives)),
        (None, None),
        ("Drive", "Days collected (target %d)" % TARGET_DAYS),
    ]
    lines += [
        (f"{d.get('model') or 'Unknown model'} ({d['serial_number']})",
         f"{d['days']} ({d['first_day']} to {d['last_day']})")
        for d in drives
    ]
    lines += [
        (None, None),
        ("Upload", "Upload the CSV export, not this workbook, on the dashboard's "
                   "Component 3 prediction page."),
        ("Prediction scope", f"The prediction model was trained on Seagate {SUPPORTED_MODEL} "
                             "hard disks. Results for other drives are not reliable."),
        ("NVMe drives", "NVMe SSDs report power-on hours, power cycles, temperature and "
                        "data read/written only; the other SMART columns stay empty."),
    ]
    for label, value in lines:
        about.append([label, value])
    about["A1"].font = Font(name="Arial", bold=True, size=13)
    for row in about.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial", size=10, bold=cell.column == 1)
    about.column_dimensions["A"].width = 38
    about.column_dimensions["B"].width = 90

    wb.save(path)
    return len(rows)
