$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
py -3.11 --version
py -3.11 -m venv ".venv"
$py=Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install numpy==1.26.4 opencv-python==4.10.0.84 matplotlib PyYAML scipy pandas tqdm Pillow requests seaborn thop timm einops tensorboard
& $py setup_model.py
