from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
command = [
    sys.executable, str(ROOT / "inference_engine.py"),
    "--rgb", str(ROOT / "samples" / "rgb"),
    "--thermal", str(ROOT / "samples" / "thermal"),
    "--device", "cpu",
    "--repo", str(ROOT),
    "--weights", str(ROOT / "checkpoints" / "ICA_CA_E1_best.pt"),
    "--output", str(ROOT / "outputs"),
]
raise SystemExit(subprocess.call(command))
