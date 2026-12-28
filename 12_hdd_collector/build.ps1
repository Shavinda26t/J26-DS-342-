# Build dist\HDDCollector-Setup.exe (one file, asks for administrator rights).
#
# Needs: Python 3.10+ and smartmontools installed in "C:\Program Files\smartmontools"
# (https://www.smartmontools.org). smartctl.exe and its GPL licence are
# bundled into the executable.
#
#   powershell -ExecutionPolicy Bypass -File build.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$smart = Join-Path $env:ProgramFiles "smartmontools"
$smartctl = Join-Path $smart "bin\smartctl.exe"
$licence = Join-Path $smart "doc\COPYING.txt"
if (-not (Test-Path $smartctl)) { throw "smartctl.exe not found at $smartctl. Install smartmontools first." }

if (-not (Test-Path ".venv")) { python -m venv .venv }
$py = ".venv\Scripts\python.exe"
& $py -m pip install --quiet --upgrade pip
& $py -m pip install --quiet -r requirements-build.txt

& $py -m pytest -q tests
if ($LASTEXITCODE -ne 0) { throw "Tests failed; not building." }

& $py -m PyInstaller --noconfirm --clean --onefile --windowed --uac-admin `
    --name HDDCollector-Setup `
    --add-binary "$smartctl;smartmontools" `
    --add-data "$licence;smartmontools" `
    --hidden-import openpyxl `
    collector_main.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }

$exe = "dist\HDDCollector-Setup.exe"
$hash = (Get-FileHash $exe -Algorithm SHA256).Hash
Write-Host ""
Write-Host "Built $exe ($([math]::Round((Get-Item $exe).Length / 1MB, 1)) MB)"
Write-Host "SHA-256: $hash"
Write-Host "Upload it as a GitHub Release asset named HDDCollector-Setup.exe."
