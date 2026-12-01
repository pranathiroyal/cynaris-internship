"""Evaluation benchmark: metrics, verdicts and subgroup (bias) analysis.

Metric targets are documented in docs/architecture.md §4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize

from disease_predictor import config
from disease_predictor.models import clinical_rules


def classification_metrics(y_true, y_pred, proba: np.ndarray | None = None, classes: list[str] | None = None) -> dict:
    """Headline metrics for a multi-class classifier.

    ``proba`` columns must be ordered like ``classes`` (i.e. ``model.classes_``).
    """
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    labels = classes if classes is not None else sorted(set(y_true))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class_recall"] = {str(c): float(r) for c, r in zip(labels, recalls, strict=True)}
    out["min_class_recall"] = float(recalls.min())

    if proba is not None and classes is not None:
        k = min(3, len(classes))
        out["top3_accuracy"] = float(top_k_accuracy_score(y_true, proba, k=k, labels=classes))
        y_bin = label_binarize(y_true, classes=classes)
        present = y_bin.sum(axis=0) > 0  # AUC undefined for classes absent from y_true
        out["roc_auc_ovr_macro"] = float(roc_auc_score(y_bin[:, present], proba[:, present], average="macro"))
        out["brier"] = float(np.mean(np.sum((proba - y_bin) ** 2, axis=1)))
    return out


def confusion_frame(y_true, y_pred, classes: list[str]) -> pd.DataFrame:
    """Confusion matrix as a labelled DataFrame (rows = true, cols = predicted)."""
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes), index=classes, columns=classes)


def top_confusions(y_true, y_pred, n: int = 5) -> list[tuple[str, str, int]]:
    """Most frequent (true, predicted) error pairs."""
    errs = pd.DataFrame({"t": list(y_true), "p": list(y_pred)}).query("t != p")
    counts = errs.value_counts().head(n)
    return [(t, p, int(c)) for (t, p), c in counts.items()]


def accuracy_verdict(correct: int, total: int) -> dict:
    """TEST_7: 68/100 -> accuracy 0.68, below the 0.85 medical threshold."""
    acc = round(correct / total, 4)
    verdict = {"accuracy": acc, "meets_client_target": acc >= config.CLIENT_MIN_ACCURACY}
    if acc < config.MEDICAL_ACCEPTABLE_ACCURACY:
        verdict["note"] = f"below_acceptable_medical_threshold_{config.MEDICAL_ACCEPTABLE_ACCURACY}"
    return verdict


def auc_verdict(auc: float) -> dict:
    """TEST_10: interpret ROC-AUC. >= 0.90 excellent -> ready for a supervised pilot."""
    bands = [
        (0.90, "excellent_discrimination"),
        (0.80, "good_discrimination"),
        (0.70, "fair_discrimination"),
        (0.60, "poor_discrimination"),
    ]
    label = next((name for cut, name in bands if auc >= cut), "fail")
    readiness = "ready_for_pilot" if auc >= 0.90 else ("needs_improvement" if auc >= 0.80 else "not_ready")
    return {"auc": auc, "verdict": label, "readiness": readiness}


def validate_diabetes_prediction(predicted_positive: bool, glucose: float, hba1c: float) -> dict:
    """TEST_6: compare a model's diabetes call against guideline thresholds.

    A positive call for a patient with normal glucose and HbA1c is a false
    positive, which suggests the model's decision threshold is set too low.
    """
    truth = clinical_rules.classify_glycaemia(glucose, hba1c) == "type2_diabetes_likely"
    if predicted_positive and not truth:
        return {"verdict": "false_positive", "diagnosis": "threshold_too_low"}
    if not predicted_positive and truth:
        return {"verdict": "false_negative", "diagnosis": "threshold_too_high"}
    return {"verdict": "true_positive" if truth else "true_negative", "diagnosis": "consistent"}


def subgroup_metrics(y_true, y_pred, groups: pd.Series) -> pd.DataFrame:
    """Accuracy and macro-F1 per subgroup (bias audit), with gap from overall."""
    df = pd.DataFrame({"y": list(y_true), "p": list(y_pred), "g": list(groups)})
    overall = accuracy_score(df.y, df.p)
    rows = []
    for g, part in df.groupby("g", observed=True):
        acc = accuracy_score(part.y, part.p)
        rows.append(
            {
                "group": g,
                "n": len(part),
                "accuracy": round(acc, 4),
                "macro_f1": round(f1_score(part.y, part.p, average="macro", zero_division=0), 4),
                "gap_vs_overall": round(acc - overall, 4),
            }
        )
    return pd.DataFrame(rows)


def drop_symptoms(X: pd.DataFrame, frac: float, random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Robustness test: randomly 'forget' ``frac`` of each row's present symptoms.

    Real patients rarely report every textbook symptom. At least one symptom
    is always kept so the input is never empty.
    """
    rng = np.random.default_rng(random_state)
    out = X.to_numpy(copy=True)
    for row in out:
        present = np.flatnonzero(row)
        n_drop = min(int(round(len(present) * frac)), len(present) - 1)
        if n_drop > 0:
            row[rng.choice(present, size=n_drop, replace=False)] = 0
    return pd.DataFrame(out, columns=X.columns, index=X.index)


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 35, 55, 200], labels=["18-35", "36-55", "56-75"])
