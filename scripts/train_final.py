"""Rebuild the serving models (Week 6 selected configs) without the full grid search.

Usage:
    python scripts/download_data.py
    python scripts/train_final.py            # -> models/symptom, models/clinical
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from disease_predictor.models.train import train_final_models  # noqa: E402

if __name__ == "__main__":
    for name, path in train_final_models().items():
        print(f"[ok] {name}: {path}")
