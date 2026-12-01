"""Model factories and persistence.

Week 3: baselines (majority-class floor, Logistic Regression, Decision Tree).
Week 6: tuned Random Forest / Gradient Boosting with MLflow logging.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from disease_predictor import config


def baseline_models() -> dict[str, BaseEstimator]:
    """Fresh, unfitted baseline estimators keyed by name."""
    rs = config.RANDOM_STATE
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": Pipeline(
            [
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, C=1.0, random_state=rs)),
            ]
        ),
        "decision_tree": DecisionTreeClassifier(max_depth=None, min_samples_leaf=1, random_state=rs),
    }


def train_baseline(name: str, X_train, y_train) -> BaseEstimator:
    """Fit one named baseline on the training split."""
    model = clone(baseline_models()[name])
    return model.fit(X_train, y_train)


def train_primary(family: str, params: dict, X_train, y_train) -> BaseEstimator:
    """Fit a primary-model configuration (grids live in ``models/experiments.py``)."""
    from disease_predictor.models.experiments import build_model

    return build_model(family, params).fit(X_train, y_train)


def save_model(model: BaseEstimator, out_dir: Path, metadata: dict) -> Path:
    """Persist model + JSON metadata (features, classes, metrics) side by side."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.joblib"
    joblib.dump(model, path)
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def load_model(out_dir: Path) -> tuple[BaseEstimator, dict]:
    model = joblib.load(out_dir / "model.joblib")
    metadata = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    return model, metadata


def feature_ranges(X) -> dict[str, list[float]]:
    """Min/max of each feature seen in training, used to flag out-of-distribution input."""
    return {c: [float(X[c].min()), float(X[c].max())] for c in X.columns}


def train_final_models(models_root: Path | None = None) -> dict[str, Path]:
    """Rebuild the Week 6 selected models on train+val and save them for serving.

    Faster than ``scripts/run_experiments.py`` (no grid search). Used by CI and tests.
    """
    from disease_predictor.data import ingest, preprocess, split

    root = Path(models_root) if models_root else config.MODEL_DIR_SYMPTOM.parent
    jobs = {
        "symptom": (
            preprocess.clean_symptom_dataset(ingest.load_symptom_dataset()),
            config.SYMPTOM_TARGET_COL,
            config.SELECTED_SYMPTOM_MODEL,
            [],
        ),
        "clinical": (
            preprocess.clean_clinical(ingest.load_clinical()),
            config.TARGET_COL,
            config.SELECTED_CLINICAL_MODEL,
            config.CLINICAL_EXCLUDED_FEATURES,
        ),
    }
    paths = {}
    for name, (df, target, (family, params), drop) in jobs.items():
        tr, va, _ = split.stratified_split(df, target=target)
        X, y = preprocess.split_xy(pd.concat([tr, va]), target)
        X = X.drop(columns=drop)
        model = train_primary(family, params, X, y)
        paths[name] = save_model(
            model,
            root / name,
            {
                "model": family,
                "params": params,
                "stage": "primary",
                "trained_on": "train+val",
                "features": list(X.columns),
                "classes": list(model.classes_),
                "excluded_features": drop,
                "feature_ranges": feature_ranges(X),
            },
        )
    return paths
