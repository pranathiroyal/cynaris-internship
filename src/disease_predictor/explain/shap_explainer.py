"""Per-prediction SHAP explanations (Lundberg & Lee, 2017).

* Tree models (Random Forest, HistGradientBoosting) -> ``shap.TreeExplainer``
  (exact, fast enough for per-request use).
* Scaled Logistic Regression pipeline -> ``shap.LinearExplainer`` on the
  standardised features.

Units: Random Forest SHAP values are in probability space; gradient-boosting and
logistic-regression values are in log-odds (margin) space. In every case a
positive value pushes the prediction *towards* the explained class.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def top_feature(shap_values: dict[str, float]) -> dict:
    """Return the feature pushing the prediction up the most (TEST_8).

    >>> top_feature({"Glucose": 0.42, "BMI": 0.31, "Gender": -0.04})["top_feature"]
    'Glucose'
    """
    name, value = max(shap_values.items(), key=lambda kv: kv[1])
    return {"top_feature": name, "shap_value": value, "explanation": f"high_{name.lower()}_primary_driver"}


class ShapExplainer:
    """Explain a fitted classifier's predictions feature by feature."""

    def __init__(self, model, background: pd.DataFrame, max_background: int = 100):
        self.model = model
        self.feature_names = list(background.columns)
        self.classes = list(model.classes_)
        bg = background.sample(min(max_background, len(background)), random_state=0)
        self.is_tree = not isinstance(model, Pipeline)
        if not self.is_tree:
            scaler, clf = model.named_steps["scale"], model.named_steps["clf"]
            self._transform = lambda X: scaler.transform(X)
            self._explainer = shap.LinearExplainer(clf, scaler.transform(bg))
            self.units = "log-odds"
        else:
            self._transform = lambda X: np.asarray(X, dtype=float)  # numpy is ~35% faster than DataFrame
            self._explainer = shap.TreeExplainer(model)
            self.units = "probability" if hasattr(model, "estimators_") else "log-odds"

    @property
    def expected_value(self) -> np.ndarray:
        return np.atleast_1d(np.asarray(self._explainer.expected_value, dtype=float))

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values as an array of shape (n_rows, n_features, n_classes).

        Tree models skip shap's built-in additivity re-check (it re-runs the model);
        additivity is verified once in the test suite instead.
        """
        data = self._transform(X[self.feature_names])
        if self.is_tree:
            vals = self._explainer.shap_values(data, check_additivity=False)
        else:
            vals = self._explainer.shap_values(data)
        if isinstance(vals, list):  # older shap: one array per class
            vals = np.stack(vals, axis=-1)
        vals = np.asarray(vals)
        if vals.ndim == 2:  # binary model: single output -> add class axis
            vals = np.stack([-vals, vals], axis=-1)
        return vals

    def explain(
        self, x_row: pd.DataFrame, top_n: int = 5, target_class: str | None = None, proba: np.ndarray | None = None
    ) -> dict:
        """Explain one row: predicted class, probability and top contributing features.

        Pass ``proba`` if the caller already has the class probabilities (avoids a second model call).
        """
        if len(x_row) != 1:
            raise ValueError("explain() expects exactly one row")
        if proba is None:
            proba = self.model.predict_proba(x_row[self.feature_names])[0]
        cls = target_class or self.classes[int(np.argmax(proba))]
        ci = self.classes.index(cls)
        sv = self.shap_values(x_row)[0, :, ci]
        order = np.argsort(-np.abs(sv))[:top_n]
        return {
            "predicted_class": cls,
            "probability": float(proba[ci]),
            "units": self.units,
            "contributions": [
                {
                    "feature": self.feature_names[i],
                    "value": float(x_row.iloc[0, x_row.columns.get_loc(self.feature_names[i])]),
                    "shap_value": float(sv[i]),
                }
                for i in order
            ],
        }

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        """Mean |SHAP| over rows and classes: overall feature importance."""
        vals = np.abs(self.shap_values(X)).mean(axis=(0, 2))
        return pd.Series(vals, index=self.feature_names).sort_values(ascending=False)

    def class_importance(self, X: pd.DataFrame, y: pd.Series, top_n: int = 3) -> dict[str, list[str]]:
        """Top features per class, explaining each row towards its true class."""
        vals = self.shap_values(X)
        out = {}
        for cls in self.classes:
            mask = (y == cls).to_numpy()
            if mask.any():
                mean = vals[mask, :, self.classes.index(cls)].mean(axis=0)
                out[cls] = [self.feature_names[i] for i in np.argsort(-mean)[:top_n]]
        return out
