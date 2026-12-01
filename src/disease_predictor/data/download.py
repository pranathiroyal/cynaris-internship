"""Fetch the public symptom-disease dataset (132 symptoms, 41 diseases).

Original source: Kaggle ``kaushil268/disease-prediction-using-machine-learning``.
Kaggle needs a login, so the identical files are fetched from a public GitHub mirror.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from disease_predictor import config

MIRROR = "https://raw.githubusercontent.com/anujdutt9/Disease-Prediction-from-Symptoms/master/dataset"
FILES = {
    config.SYMPTOM_TRAIN_CSV: f"{MIRROR}/training_data.csv",
    config.SYMPTOM_TEST_CSV: f"{MIRROR}/test_data.csv",
}


def download_symptom_dataset(force: bool = False) -> list[Path]:
    """Download the dataset if it is not already present. Returns the files written."""
    written = []
    for dest, url in FILES.items():
        if dest.exists() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https URL
            data = resp.read()
        dest.write_bytes(data)
        print(f"[download] {dest.name}: {len(data):,} bytes sha256={hashlib.sha256(data).hexdigest()[:16]}")
        written.append(dest)
    return written
