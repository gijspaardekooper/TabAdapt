import os
from pathlib import Path

ROOT_DIR: Path = Path(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR: Path = ROOT_DIR / "datasets"
OUTPUT_DIR: Path = ROOT_DIR / "output"
BASELINE_DIR: Path = OUTPUT_DIR / "baseline"

dirs = [
    DATASETS_DIR,
    OUTPUT_DIR,
    BASELINE_DIR,
]
for d in dirs:
    os.makedirs(d, exist_ok=True)
