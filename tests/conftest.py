"""Shared fixtures. Integration tests need trained serving models: if models/ is
missing (fresh clone / CI) they are rebuilt once from the Week 6 selected configs."""

import os

import pytest

from disease_predictor import config


@pytest.fixture(scope="session")
def models_root(tmp_path_factory):
    root = config.MODEL_DIR_SYMPTOM.parent
    if all((root / n / "model.joblib").exists() for n in ("symptom", "clinical")):
        return root
    if not config.SYMPTOM_TRAIN_CSV.exists():
        pytest.skip("public dataset missing - run scripts/download_data.py")
    from disease_predictor.models.train import train_final_models

    tmp = tmp_path_factory.mktemp("models")
    train_final_models(tmp)
    return tmp


@pytest.fixture(scope="session")
def client(models_root):
    from fastapi.testclient import TestClient

    os.environ["DISEASE_MODELS_DIR"] = str(models_root)
    from disease_predictor.api.main import app

    with TestClient(app) as c:
        yield c
