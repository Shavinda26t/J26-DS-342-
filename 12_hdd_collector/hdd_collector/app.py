"""Desktop window: install, see progress towards 30 days, export."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from datetime import date
from tkinter import filedialog, messagebox, ttk

from . import TARGET_DAYS, __version__, export, install, store
from .smart import SUPPORTED_MODEL
from .runner import collect_today

TITLE = "HDD Data Collector"


class CollectorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(f"{TITLE} {__version__}")
        self.geometry("860x480")
        self.minsize(720, 400)
        style = ttk.Style(self)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        self.content = ttk.Frame(self, padding=16)
        self.content.pack(fill="both", expand=True)
        if install.is_frozen() and not install.is_installed():
            self.show_installer()
        else:
            self.show_main()

    # ---------------------------------------------------------------- views
    def _clear(self) -> None:
        for child in self.content.winfo_children():
            child.destroy()

    def show_installer(self) -> None:
        self._clear()
        ttk.Label(self.content, text=TITLE, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        text = (
            "This program records the SMART health data of every disk in this PC "
            "once a day, so that after 30 days you can export the history and "
            "upload it to the HDD Health Framework dashboard.\n\n"
            "Installing will:\n"
            f"  • copy the program to {install.install_dir()}\n"
            f"  • collect automatically every day at {install.DAILY_TIME} and 5 minutes after start-up\n"
            f"  • keep the data on this PC only, in {store.data_dir()}\n\n"
            "Nothing is sent over the network."
        )
        ttk.Label(self.content, text=text, justify="left", wraplength=780).pack(anchor="w", pady=12)
        ttk.Button(self.content, text="Install and start collecting",
                   command=self.do_install).pack(anchor="w")

    def show_main(self) -> None:
        self._clear()
        top = ttk.Frame(self.content)
        top.pack(fill="x")
        ttk.Label(top, text=TITLE, font=("Segoe UI", 16, "bold")).pack(side="left")
        self.progress_label = ttk.Label(top, font=("Segoe UI", 10))
        self.progress_label.pack(side="right")

        columns = ("model", "serial", "type", "days", "first", "last", "prediction")
        headings = ("Drive model", "Serial number", "Type", f"Days (of {TARGET_DAYS})",
                    "First day", "Last day", "Prediction")
        widths = (200, 150, 60, 90, 90, 90, 110)
        self.table = ttk.Treeview(self.content, columns=columns, show="headings", height=8)
        for col, head, width in zip(columns, headings, widths):
            self.table.heading(col, text=head)
            self.table.column(col, width=width, anchor="w")
        self.table.pack(fill="both", expand=True, pady=(12, 8))

        self.progress = ttk.Progressbar(self.content, maximum=TARGET_DAYS)
        self.progress.pack(fill="x")

        buttons = ttk.Frame(self.content)
        buttons.pack(fill="x", pady=10)
        self.collect_button = ttk.Button(buttons, text="Collect now", command=self.do_collect)
        self.collect_button.pack(side="left")
        ttk.Button(buttons, text="Export CSV (for upload)…",
                   command=self.do_export_csv).pack(side="left", padx=6)
        ttk.Button(buttons, text="Export Excel…", command=self.do_export_xlsx).pack(side="left")
        ttk.Button(buttons, text="Open data folder",
                   command=lambda: os.startfile(store.data_dir())).pack(side="left", padx=6)
        if install.is_installed():
            ttk.Button(buttons, text="Uninstall…", command=self.do_uninstall).pack(side="right")

        self.status = ttk.Label(self.content, wraplength=820, justify="left", foreground="#555555")
        self.status.pack(anchor="w")
        ttk.Label(
            self.content, wraplength=820, justify="left", foreground="#555555",
            text=(f"Dashboard predictions are reliable only for Seagate {SUPPORTED_MODEL} hard "
                  "disks, the model they were trained on. Other drives are still recorded."),
        ).pack(anchor="w", pady=(4, 0))
        self.refresh()

    # -------------------------------------------------------------- actions
    def refresh(self) -> None:
        self.table.delete(*self.table.get_children())
        drives = store.summary()
        for d in drives:
            supported = SUPPORTED_MODEL in (d.get("model") or "").upper()
            self.table.insert("", "end", values=(
                d.get("model") or "Unknown", d["serial_number"], d.get("protocol") or "",
                d["days"], d["first_day"], d["last_day"],
                "Supported" if supported else "Not supported",
            ))
        days = max((d["days"] for d in drives), default=0)
        self.progress["value"] = min(days, TARGET_DAYS)
        self.progress_label.config(
            text=(f"{days} of {TARGET_DAYS} days collected" if days < TARGET_DAYS
                  else f"{days} days collected: ready to export")
        )
        run = store.last_run()
        if run is None:
            message = "No collection yet. Click 'Collect now' or wait for the daily run."
        else:
            message = f"Last collection: {run['collected_at'].replace('T', ' ')}, {run['drives']} drive(s) read."
            if run["errors"]:
                message += " Not read: " + "; ".join(run["errors"])
        self.status.config(text=message)

    def do_install(self) -> None:
        try:
            install.install()
        except Exception as exc:  # noqa: BLE001 - shown to the user
            messagebox.showerror(TITLE, f"Installation failed:\n{exc}")
            return
        self.show_main()
        self.do_collect()

    def do_collect(self) -> None:
        self.collect_button.config(state="disabled", text="Collecting…")

        def work():
            try:
                result = collect_today()
                error = None
            except Exception as exc:  # noqa: BLE001
                result, error = None, str(exc)
            self.after(0, lambda: self._collect_done(result, error))

        threading.Thread(target=work, daemon=True).start()

    def _collect_done(self, result, error) -> None:
        self.collect_button.config(state="normal", text="Collect now")
        if error:
            messagebox.showerror(TITLE, f"Collection failed:\n{error}")
        self.refresh()

    def _ask_path(self, extension: str, kind: str):
        return filedialog.asksaveasfilename(
            parent=self, defaultextension=extension,
            initialfile=f"hdd_smart_history_{date.today():%Y%m%d}{extension}",
            filetypes=[(kind, f"*{extension}")],
        )

    def do_export_csv(self) -> None:
        path = self._ask_path(".csv", "CSV file")
        if path:
            n = export.export_csv(store.history(), path)
            messagebox.showinfo(TITLE, f"Saved {n} rows to\n{path}\n\n"
                                       "Upload this file on the dashboard's prediction page.")

    def do_export_xlsx(self) -> None:
        path = self._ask_path(".xlsx", "Excel workbook")
        if path:
            n = export.export_xlsx(store.history(), store.summary(), path)
            messagebox.showinfo(TITLE, f"Saved {n} rows to\n{path}")

    def do_uninstall(self) -> None:
        if not messagebox.askyesno(TITLE, "Stop collecting and remove HDD Data Collector?"):
            return
        remove = messagebox.askyesno(
            TITLE, "Also delete the collected data?\n\nChoose No to keep it in "
                   f"{store.data_dir()}.")
        install.uninstall(remove_data=remove)
        messagebox.showinfo(TITLE, "HDD Data Collector was removed.")
        self.destroy()


def main() -> None:
    CollectorApp().mainloop()
