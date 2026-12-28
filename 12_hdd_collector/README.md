# HDD Data Collector

A small Windows agent that records the SMART health data of every disk in a
PC once a day. After 30 days the history is exported as a CSV in the
dashboard's upload format (`upload_template.csv`) and uploaded on the
Component 3 prediction page. An Excel copy is exported for reading.

The dashboard header links to the installer ("Data collector", with a "?"
that explains the steps).

## What it does

| Step | Detail |
|---|---|
| Install | `HDDCollector-Setup.exe` asks for administrator rights once, copies itself to `C:\Program Files\HDDCollector\HDDCollector.exe`, adds a Start-menu shortcut and an Apps & features entry |
| Collect | Two scheduled tasks run `HDDCollector.exe collect` as SYSTEM: daily at 12:00 and 5 minutes after start-up, so a day missed while the PC was off is caught up. A second run on the same day replaces that day's row |
| Store | `C:\ProgramData\HDDCollector\smart_history.db` (SQLite, one row per drive per day) and `collector.log`. Nothing is sent over the network |
| Export | **CSV**: exactly the upload template columns. **Excel**: SMART data plus drive details, NVMe health, and an About sheet with days collected per drive |
| Uninstall | From the app, from Apps & features, or `HDDCollector.exe uninstall [--remove-data]` |

SMART data is read with `smartctl` from [smartmontools](https://www.smartmontools.org),
bundled in the executable together with its GPL licence (`COPYING.txt`).

## Drive support

| Drive | What is recorded |
|---|---|
| SATA/ATA hard disks | All 16 upload columns (`smart_1_raw` … `smart_242_raw`); temperature uses smartctl's decoded current value |
| NVMe SSDs | Power-on hours (9), power cycles (12), temperature (194), data written/read as 512-byte LBAs (241/242). The other columns stay empty; the full NVMe health log goes to the Excel export |
| Disks smartctl cannot open (USB enclosures, RAID) | Listed as "not read" in the app and the log |

The prediction model was trained on Seagate **ST12000NM0008** hard disks. The
collector records any drive, but predictions for other models, and for SSDs,
are not reliable. The app marks each drive as supported or not.

## Build

Needs Python 3.10+ and smartmontools installed in `C:\Program Files\smartmontools`.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1
```

The script creates `.venv`, installs `requirements-build.txt`, runs the tests
and builds `dist\HDDCollector-Setup.exe` (about 14 MB, one file). `build/`,
`dist/`, `.venv/` and the generated `.spec` are git-ignored.

## Publish

The dashboard button links to
`https://github.com/Shavinda26t/J26-DS-342-/releases/latest/download/HDDCollector-Setup.exe`.
To publish a version: on GitHub, **Releases → Draft a new release**, tag it
(for example `collector-v1.0.0`), attach `dist\HDDCollector-Setup.exe` with
exactly that file name, and publish. A different URL can be set with
`VITE_COLLECTOR_DOWNLOAD_URL` in the frontend `.env`.

The executable is not code-signed, so Windows SmartScreen shows "Windows
protected your PC"; users choose **More info → Run anyway**. Signing needs a
code-signing certificate.

## Command line

```
HDDCollector.exe                    open the window (installs on first run)
HDDCollector.exe collect            one collection run
HDDCollector.exe export --csv out.csv --xlsx out.xlsx
HDDCollector.exe status
HDDCollector.exe install | uninstall [--remove-data]
```

## Tests

```bash
python -m pytest 12_hdd_collector/tests
```

They parse recorded smartctl output for a Seagate ST12000NM0008 and an NVMe
SSD, check one row per drive per day, and check that the CSV header equals
`upload_template.csv`.
