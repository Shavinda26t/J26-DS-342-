"""Install and uninstall the agent on Windows.

Installing copies the executable to Program Files, registers two scheduled
tasks that run `HDDCollector.exe collect` as SYSTEM (daily at 12:00 and
5 minutes after start-up, so a day missed while the PC was off is caught
up), adds a Start-menu shortcut and an Apps & features entry. A collection
on the same day replaces that day's row, so extra runs are harmless.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import APP_NAME, __version__

DISPLAY_NAME = "HDD Data Collector"
TASK_DAILY = rf"{APP_NAME}\Daily collection"
TASK_STARTUP = rf"{APP_NAME}\Collection at start-up"
DAILY_TIME = "12:00"
UNINSTALL_KEY = rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{APP_NAME}"

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def install_dir() -> Path:
    return Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / APP_NAME


def installed_exe() -> Path:
    return install_dir() / f"{APP_NAME}.exe"


def shortcut_path() -> Path:
    programs = Path(os.environ.get("ProgramData", r"C:\ProgramData"))
    return programs / "Microsoft" / "Windows" / "Start Menu" / "Programs" / f"{DISPLAY_NAME}.lnk"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def running_installed_copy() -> bool:
    try:
        return Path(sys.executable).resolve() == installed_exe().resolve()
    except OSError:
        return False


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, creationflags=_NO_WINDOW)


def task_exists(name: str) -> bool:
    return _run(["schtasks", "/Query", "/TN", name]).returncode == 0


def is_installed() -> bool:
    return installed_exe().is_file() and task_exists(TASK_DAILY)


def _create_task(name: str, schedule: list[str]) -> None:
    command = f'"{installed_exe()}" collect'
    result = _run(["schtasks", "/Create", "/F", "/TN", name, "/TR", command,
                   "/RU", "SYSTEM", "/RL", "HIGHEST", *schedule])
    if result.returncode != 0:
        raise RuntimeError(f"Could not create the scheduled task '{name}': "
                           f"{(result.stderr or result.stdout).strip()}")


def _create_shortcut() -> None:
    link, target = str(shortcut_path()), str(installed_exe())
    script = (
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut($args[0]);"
        "$s.TargetPath=$args[1];$s.Description='Collect SMART data daily';$s.Save()"
    )
    _run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script, link, target])


def _register_uninstall_entry() -> None:
    import winreg

    exe = str(installed_exe())
    with winreg.CreateKeyEx(winreg.HKEY_LOCAL_MACHINE, UNINSTALL_KEY, 0, winreg.KEY_WRITE) as key:
        for name, value in {
            "DisplayName": DISPLAY_NAME,
            "DisplayVersion": __version__,
            "Publisher": "HDD Health Framework (research project)",
            "DisplayIcon": exe,
            "InstallLocation": str(install_dir()),
            "UninstallString": f'"{exe}" uninstall',
        }.items():
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)


def install() -> None:
    """Copy the running executable into Program Files and schedule it."""
    if not is_frozen():
        raise RuntimeError("Install from the built HDDCollector-Setup.exe, not from source.")
    install_dir().mkdir(parents=True, exist_ok=True)
    if not running_installed_copy():
        shutil.copy2(sys.executable, installed_exe())
    _create_task(TASK_DAILY, ["/SC", "DAILY", "/ST", DAILY_TIME])
    _create_task(TASK_STARTUP, ["/SC", "ONSTART", "/DELAY", "0005:00"])
    _create_shortcut()
    _register_uninstall_entry()


def uninstall(remove_data: bool = False) -> None:
    """Remove tasks, shortcut and registry entry; the program folder is
    deleted a few seconds after this process exits."""
    for name in (TASK_DAILY, TASK_STARTUP):
        _run(["schtasks", "/Delete", "/F", "/TN", name])
    try:
        shortcut_path().unlink()
    except FileNotFoundError:
        pass
    try:
        import winreg
        winreg.DeleteKey(winreg.HKEY_LOCAL_MACHINE, UNINSTALL_KEY)
    except OSError:
        pass
    if remove_data:
        from .store import data_dir
        shutil.rmtree(data_dir(), ignore_errors=True)
    folder = install_dir()
    if folder.exists():
        # A running .exe cannot delete itself: let cmd do it after we exit.
        subprocess.Popen(
            ["cmd", "/c", f'ping -n 4 127.0.0.1 >nul & rmdir /s /q "{folder}"'],
            creationflags=_NO_WINDOW | getattr(subprocess, "DETACHED_PROCESS", 0),
            close_fds=True,
        )
