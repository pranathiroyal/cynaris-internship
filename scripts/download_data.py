"""Download the public symptom-disease dataset into data/raw/symptom_disease/.

Usage:
    python scripts/download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from disease_predictor.data.download import download_symptom_dataset  # noqa: E402

if __name__ == "__main__":
    written = download_symptom_dataset()
    print(f"[ok] {len(written)} file(s) downloaded" if written else "[skip] dataset already present")
