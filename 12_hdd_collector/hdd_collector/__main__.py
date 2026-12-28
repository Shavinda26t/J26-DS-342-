"""Command line. Without arguments the window opens.

    HDDCollector.exe                 open the window (installs on first run)
    HDDCollector.exe collect         one collection run (used by the scheduled tasks)
    HDDCollector.exe export --csv out.csv --xlsx out.xlsx
    HDDCollector.exe status
    HDDCollector.exe install | uninstall [--remove-data]
"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="HDDCollector")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("collect", help="read all disks once and save today's row")
    exp = sub.add_parser("export", help="export the collected history")
    exp.add_argument("--csv", help="dashboard upload CSV")
    exp.add_argument("--xlsx", help="Excel workbook")
    sub.add_parser("status", help="days collected per drive")
    sub.add_parser("install", help="install and schedule daily collection")
    uni = sub.add_parser("uninstall", help="remove the scheduled tasks and program")
    uni.add_argument("--remove-data", action="store_true", help="also delete collected data")
    args = parser.parse_args(argv)

    if args.command is None:
        from .app import main as gui
        gui()
        return 0

    from . import export, install, store
    from .runner import collect_today, log, setup_logging

    if args.command == "collect":
        try:
            result = collect_today()
        except Exception as exc:  # noqa: BLE001 - scheduled runs must log, not crash silently
            setup_logging()
            log.exception("collection failed")
            print(f"Collection failed: {exc}", file=sys.stderr)
            return 1
        print(f"{result['date']}: {result['drives']} drive(s) read")
        for note in result["errors"]:
            print(f"  not read: {note}")
        return 0
    if args.command == "export":
        if not (args.csv or args.xlsx):
            parser.error("give --csv and/or --xlsx")
        rows = store.history()
        if args.csv:
            print(f"CSV: {export.export_csv(rows, args.csv)} rows -> {args.csv}")
        if args.xlsx:
            print(f"Excel: {export.export_xlsx(rows, store.summary(), args.xlsx)} rows -> {args.xlsx}")
        return 0
    if args.command == "status":
        drives = store.summary()
        if not drives:
            print("No data collected yet.")
        for d in drives:
            print(f"{d.get('model') or 'Unknown'} {d['serial_number']}: {d['days']} day(s), "
                  f"{d['first_day']} to {d['last_day']}")
        return 0
    if args.command == "install":
        install.install()
        print(f"Installed to {install.install_dir()}")
        return 0
    if args.command == "uninstall":
        install.uninstall(remove_data=args.remove_data)
        print("Uninstalled.")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
