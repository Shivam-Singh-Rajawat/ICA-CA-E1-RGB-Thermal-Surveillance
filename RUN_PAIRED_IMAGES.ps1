$ErrorActionPreference="Stop"
$py=Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
if (!(Test-Path $py)){throw "Run SETUP_WINDOWS.ps1 first"}
& $py (Join-Path $PSScriptRoot "test_paired_images.py")
