param([int]$Camera=0,[string]$Device="cpu",[int]$ImgSize=416)
$ErrorActionPreference="Stop"
$py=Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
if (!(Test-Path $py)){throw "Run SETUP_WINDOWS.ps1 first"}
& $py (Join-Path $PSScriptRoot "webcam_test.py") --camera $Camera --device $Device --img-size $ImgSize
