"""Week 6 experiment definitions: model families, hyperparameter grids, CV scoring.

Selection protocol (test set is never used for selection):
  * 5-fold stratified CV on train+val.
  * Clinical model  -> score = CV macro-F1.
  * Symptom model   -> score = mean(CV macro-F1 on full input,
                                    CV macro-F1 with 50% of symptoms removed).
    Clean accuracy saturates near 1.0 on this dataset, so robustness to
    incomplete symptom reports is what actually separates configurations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from disease_predictor import config
from disease_predictor.models.evaluate import drop_symptoms

RS = config.RANDOM_STATE


def build_model(family: str, params: dict) -> BaseEstimator:
    """Instantiate a model family with the given hyperparameters."""
    if family == "logistic_regression":
        return Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=5000, random_state=RS, **params))]
        )
    if family == "random_forest":
        return RandomForestClassifier(random_state=RS, n_jobs=-1, **params)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=RS, early_stopping=False, **params)
    raise ValueError(f"Unknown model family: {family}")


# Each entry: (family, params). Every family has >= 2 configurations.
SYMPTOM_GRID: list[tuple[str, dict]] = [
    ("logistic_regression", {"C": 0.1}),
    ("logistic_regression", {"C": 1.0}),
    ("logistic_regression", {"C": 10.0}),
    ("random_forest", {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1}),
    ("random_forest", {"n_estimators": 500, "max_features": 0.3, "min_samples_leaf": 1}),
    (
        "random_forest",
        {
            "n_estimators": 300,
            "max_features": "sqrt",
            "min_samples_leaf": 1,
            "max_samples": 0.7,
            "class_weight": "balanced",
        },
    ),
    # min_samples_leaf must be tiny: classes have only 5-10 unique profiles.
    ("hist_gradient_boosting", {"learning_rate": 0.1, "max_iter": 100, "max_depth": 3, "min_samples_leaf": 1}),
    (
        "hist_gradient_boosting",
        {"learning_rate": 0.05, "max_iter": 200, "max_depth": None, "min_samples_leaf": 2, "l2_regularization": 1.0},
    ),
]

CLINICAL_GRID: list[tuple[str, dict]] = [
    ("logistic_regression", {"C": 0.1}),
    ("logistic_regression", {"C": 1.0}),
    ("random_forest", {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1}),
    ("random_forest", {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 3}),
    ("random_forest", {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 2, "max_features": 0.5}),
    ("hist_gradient_boosting", {"learning_rate": 0.1, "max_iter": 200, "max_depth": 3, "min_samples_leaf": 20}),
    (
        "hist_gradient_boosting",
        {"learning_rate": 0.05, "max_iter": 300, "max_depth": 4, "min_samples_leaf": 10, "l2_regularization": 1.0},
    ),
    (
        "hist_gradient_boosting",
        {"learning_rate": 0.03, "max_iter": 300, "max_depth": 2, "min_samples_leaf": 20, "l2_regularization": 0.5},
    ),
]


def cv_evaluate(
    model: BaseEstimator, X: pd.DataFrame, y: pd.Series, dropout: float | None = None, n_splits: int = 5
) -> dict:
    """Stratified k-fold CV. If ``dropout`` is set, also score each fold's
    validation rows with that fraction of symptoms removed."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RS)
    rows = []
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        X_va, y_va = X.iloc[va], y.iloc[va]
        pred = m.predict(X_va)
        r = {
            "accuracy": accuracy_score(y_va, pred),
            "macro_f1": f1_score(y_va, pred, average="macro", zero_division=0),
            "top3_accuracy": top_k_accuracy_score(y_va, m.predict_proba(X_va), k=3, labels=m.classes_),
        }
        if dropout:
            X_drop = drop_symptoms(X_va, dropout, random_state=RS + fold)
            p_drop = m.predict(X_drop)
            r["dropout_accuracy"] = accuracy_score(y_va, p_drop)
            r["dropout_macro_f1"] = f1_score(y_va, p_drop, average="macro", zero_division=0)
            r["dropout_top3_accuracy"] = top_k_accuracy_score(y_va, m.predict_proba(X_drop), k=3, labels=m.classes_)
        rows.append(r)
    df = pd.DataFrame(rows)
    out = {f"cv_{k}": float(v) for k, v in df.mean().items()}
    out.update({f"cv_{k}_std": float(v) for k, v in df.std(ddof=0).items()})
    return out


def selection_score(cv: dict, robust: bool) -> float:
    if robust:
        return float(np.mean([cv["cv_macro_f1"], cv["cv_dropout_macro_f1"]]))
    return cv["cv_macro_f1"]
