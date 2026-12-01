"""Week 6 tests: experiment grids, CV scoring, SHAP explainer, saved primary models."""

import numpy as np
import pandas as pd
import pytest

from disease_predictor import config
from disease_predictor.explain.shap_explainer import ShapExplainer
from disease_predictor.models import experiments as exp
from disease_predictor.models import train


@pytest.fixture(scope="module")
def toy():
    """Small 3-class problem: class decided by which symptom is present."""
    rng = np.random.default_rng(0)
    rows, labels = [], []
    for i, cls in enumerate("ABC"):
        for _ in range(20):
            x = (rng.random(5) < 0.1).astype(int)
            x[i] = 1
            rows.append(x)
            labels.append(cls)
    return pd.DataFrame(rows, columns=[f"s{i}" for i in range(5)]), pd.Series(labels)


@pytest.mark.parametrize("grid", [exp.SYMPTOM_GRID, exp.CLINICAL_GRID])
def test_every_family_has_at_least_two_configs(grid):
    families = pd.Series([f for f, _ in grid]).value_counts()
    assert set(families.index) == {"logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert (families >= 2).all()


def test_build_model_rejects_unknown_family():
    with pytest.raises(ValueError):
        exp.build_model("xgboost", {})


def test_cv_evaluate_reports_dropout_metrics(toy):
    X, y = toy
    res = exp.cv_evaluate(exp.build_model("random_forest", {"n_estimators": 20}), X, y, dropout=0.5)
    assert {"cv_accuracy", "cv_macro_f1", "cv_dropout_accuracy", "cv_dropout_macro_f1"} <= res.keys()
    assert res["cv_accuracy"] > 0.9


def test_selection_score_robust_averages_clean_and_dropout():
    cv = {"cv_macro_f1": 1.0, "cv_dropout_macro_f1": 0.8}
    assert exp.selection_score(cv, robust=True) == pytest.approx(0.9)
    assert exp.selection_score(cv, robust=False) == 1.0


@pytest.mark.parametrize(
    "family, params",
    [
        ("random_forest", {"n_estimators": 30}),
        ("hist_gradient_boosting", {"max_iter": 30, "min_samples_leaf": 2}),
        ("logistic_regression", {"C": 1.0}),
    ],
)
def test_shap_explainer_shapes_and_explanation(toy, family, params):
    X, y = toy
    model = train.train_primary(family, params, X, y)
    e = ShapExplainer(model, X)
    assert e.shap_values(X.iloc[:4]).shape == (4, 5, 3)
    out = e.explain(X.iloc[[0]], top_n=3)
    assert out["predicted_class"] == "A"
    assert out["contributions"][0]["feature"] == "s0"  # the defining symptom drives it
    assert len(out["contributions"]) == 3


def test_random_forest_shap_is_additive(toy):
    """Base value + sum of SHAP values = predicted probability (local accuracy)."""
    X, y = toy
    model = train.train_primary("random_forest", {"n_estimators": 30}, X, y)
    e = ShapExplainer(model, X)
    sv = e.shap_values(X.iloc[[5]])[0]
    base = np.asarray(e._explainer.expected_value)
    np.testing.assert_allclose(base + sv.sum(axis=0), model.predict_proba(X.iloc[[5]])[0], atol=1e-6)


def test_explain_requires_single_row(toy):
    X, y = toy
    e = ShapExplainer(train.train_primary("random_forest", {"n_estimators": 10}, X, y), X)
    with pytest.raises(ValueError):
        e.explain(X.iloc[:2])


@pytest.mark.skipif(not (config.MODEL_DIR_CLINICAL / "metadata.json").exists(), reason="run scripts/run_experiments.py")
def test_saved_clinical_model_excludes_gender():
    model, meta = train.load_model(config.MODEL_DIR_CLINICAL)
    assert meta["stage"] == "primary"
    assert "Gender_M" not in meta["features"]
    assert list(model.classes_) == meta["classes"]
