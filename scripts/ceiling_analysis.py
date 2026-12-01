"""Is 0.80 accuracy reachable on the client clinical data (without gender)?

Two pieces of evidence, written to reports/ceiling_analysis.json:
  1. Model-family sweep - very different model families (Naive Bayes, RBF-SVM)
     land at the same CV accuracy as tuned RF/GBM -> a data limit, not a model limit.
  2. Simulated Bayes-optimal accuracy - fit per-class symptom rates (Bernoulli)
     and Glucose/SpO2 (Gaussian), sample 20k patients per class from that
     generative model, and classify them with the true likelihoods. Under the
     class-conditional-independence assumption (which the per-class rates suggest the data
     was generated with), no model can beat this accuracy.

Usage:
    python scripts/ceiling_analysis.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from disease_predictor import config  # noqa: E402
from disease_predictor.data import ingest, preprocess  # noqa: E402

CONTINUOUS = ["Glucose_mg_dL", "SpO2"]  # the only vitals that differ between classes


def simulated_bayes_accuracy(X, y, n_per_class: int = 20_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    classes = sorted(y.unique())
    sym = config.SYMPTOM_COLS
    p = {k: X.loc[y == k, sym].mean().clip(0.01, 0.99).to_numpy() for k in classes}
    g = {k: (X.loc[y == k, CONTINUOUS].mean().to_numpy(), X.loc[y == k, CONTINUOUS].std().to_numpy()) for k in classes}

    def loglik(xs, xc, k):
        m, s = g[k]
        symptom_ll = (xs * np.log(p[k]) + (1 - xs) * np.log(1 - p[k])).sum(1)
        vitals_ll = (-0.5 * ((xc - m) / s) ** 2 - np.log(s)).sum(1)
        return symptom_ll + vitals_ll

    per_class = {}
    for k in classes:
        xs = (rng.random((n_per_class, len(sym))) < p[k]).astype(float)
        xc = rng.normal(*g[k], size=(n_per_class, len(CONTINUOUS)))
        ll = np.stack([loglik(xs, xc, j) for j in classes], axis=1)
        per_class[k] = float((np.array(classes)[ll.argmax(1)] == k).mean())
    return {"overall": float(np.mean(list(per_class.values()))), "per_class": per_class}


def main() -> None:
    clean = preprocess.clean_clinical(ingest.load_clinical())
    X, y = preprocess.split_xy(clean)
    X = X.drop(columns=config.CLINICAL_EXCLUDED_FEATURES)
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    sweep = {
        "gaussian_naive_bayes": GaussianNB(),
        "rbf_svm": make_pipeline(StandardScaler(), SVC(C=1.0)),
    }
    out = {"model_family_cv5_accuracy": {n: float(cross_val_score(m, X, y, cv=cv).mean()) for n, m in sweep.items()}}
    out["simulated_bayes_optimal_accuracy"] = simulated_bayes_accuracy(X, y)
    for n, v in out["model_family_cv5_accuracy"].items():
        print(f"{n:<22} CV5 accuracy = {v:.3f}")
    b = out["simulated_bayes_optimal_accuracy"]
    print(f"Simulated Bayes-optimal accuracy = {b['overall']:.3f}")
    print("  per class: " + ", ".join(f"{k} {v:.2f}" for k, v in b["per_class"].items()))
    path = config.REPORTS_DIR / "ceiling_analysis.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
