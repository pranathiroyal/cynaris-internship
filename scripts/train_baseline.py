"""Week 3 baseline benchmark.

Trains majority-class / Logistic Regression / Decision Tree baselines on
  A. the public 41-disease symptom dataset (de-duplicated, 70/15/15 split)
  B. the client 8-class clinical dataset (70/15/15 split)
  C. the 6-intent text samples (5-fold CV, TF-IDF + LR)
and writes reports/baseline_metrics.json + confusion matrices + best models.

Usage:
    python scripts/download_data.py      # once
    python scripts/train_baseline.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from disease_predictor import config  # noqa: E402
from disease_predictor.data import ingest, preprocess, split  # noqa: E402
from disease_predictor.models import evaluate as ev  # noqa: E402
from disease_predictor.models import train  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)  # small-class CV warnings
REPORTS = config.REPORTS_DIR


def fmt(m: dict) -> str:
    keys = ["accuracy", "macro_f1", "top3_accuracy", "roc_auc_ovr_macro", "min_class_recall"]
    return "  ".join(f"{k}={m[k]:.3f}" for k in keys if k in m)


def benchmark(name, X_tr, y_tr, X_va, y_va, X_te, y_te, cv_X, cv_y) -> tuple[dict, dict]:
    """Fit every baseline; return metrics per model and fitted models."""
    results, fitted = {}, {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    for model_name in train.baseline_models():
        model = train.train_baseline(model_name, X_tr, y_tr)
        classes = list(model.classes_)
        res = {
            "val": ev.classification_metrics(y_va, model.predict(X_va), model.predict_proba(X_va), classes),
            "test": ev.classification_metrics(y_te, model.predict(X_te), model.predict_proba(X_te), classes),
        }
        cv = cross_val_score(train.baseline_models()[model_name], cv_X, cv_y, cv=skf, scoring="accuracy")
        res["cv5_accuracy_mean"], res["cv5_accuracy_std"] = float(cv.mean()), float(cv.std())
        results[model_name], fitted[model_name] = res, model
        print(f"  [{name}] {model_name:<20} VAL {fmt(res['val'])}")
        print(f"  [{name}] {'':<20} TEST {fmt(res['test'])}  CV5={cv.mean():.3f}±{cv.std():.3f}")
    return results, fitted


def pick_best(results: dict) -> str:
    """Model selection uses validation macro-F1 only (test set stays untouched)."""
    candidates = {k: v for k, v in results.items() if k != "majority_class"}
    return max(candidates, key=lambda k: candidates[k]["val"]["macro_f1"])


def run_symptom() -> dict:
    target = config.SYMPTOM_TARGET_COL
    raw = ingest.load_symptom_dataset()
    clean = preprocess.clean_symptom_dataset(raw)
    print(
        f"\n[A] Symptom dataset: raw={len(raw)} rows -> unique={len(clean)}, "
        f"{clean[target].nunique()} diseases, {clean.shape[1] - 1} symptoms"
    )
    tr, va, te = split.stratified_split(clean, target=target)
    print(f"    split train={len(tr)} val={len(va)} test={len(te)}")
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (preprocess.split_xy(d, target) for d in (tr, va, te))
    X_all, y_all = preprocess.split_xy(clean, target)
    results, fitted = benchmark("symptom", X_tr, y_tr, X_va, y_va, X_te, y_te, X_all, y_all)

    best = pick_best(results)
    model = fitted[best]
    classes = list(model.classes_)

    # Robustness: patients report only some of their symptoms.
    robustness = {}
    for frac in (0.3, 0.5):
        X_drop = ev.drop_symptoms(X_te, frac)
        robustness[f"drop_{int(frac * 100)}pct"] = {
            m: ev.classification_metrics(y_te, f.predict(X_drop), f.predict_proba(X_drop), list(f.classes_))
            for m, f in fitted.items()
            if m != "majority_class"
        }
        print(
            f"    robustness drop {frac:.0%}: "
            + "  ".join(
                f"{m}: acc={r['accuracy']:.3f} top3={r['top3_accuracy']:.3f}"
                for m, r in robustness[f"drop_{int(frac * 100)}pct"].items()
            )
        )

    # Leakage demo: the dataset's own Testing.csv overlaps training almost entirely.
    raw_test = preprocess.clean_symptom_dataset(ingest.load_symptom_dataset(config.SYMPTOM_TEST_CSV), dedupe=False)
    X_rt, y_rt = preprocess.split_xy(raw_test[clean.columns], target)
    overlap = int(raw_test.merge(clean, how="inner").shape[0])
    leaky_model = train.train_baseline(best, X_all, y_all)
    leaky_acc = float((leaky_model.predict(X_rt) == y_rt).mean())
    print(
        f"    provided Testing.csv: {overlap}/{len(raw_test)} rows also in training "
        f"-> accuracy {leaky_acc:.3f} (inflated)"
    )

    ev.confusion_frame(y_te, model.predict(X_te), classes).to_csv(REPORTS / "confusion_symptom_baseline.csv")
    train.save_model(
        model,
        config.MODEL_DIR_SYMPTOM,
        {
            "model": best,
            "stage": "baseline",
            "features": list(X_tr.columns),
            "classes": classes,
            "test_metrics": {k: v for k, v in results[best]["test"].items() if k != "per_class_recall"},
        },
    )

    return {
        "dataset": {
            "raw_rows": len(raw),
            "unique_rows": len(clean),
            "n_classes": int(clean[target].nunique()),
            "n_features": int(X_tr.shape[1]),
            "split": [len(tr), len(va), len(te)],
        },
        "models": results,
        "best_model": best,
        "robustness_test": robustness,
        "provided_testing_csv": {
            "rows": len(raw_test),
            "rows_seen_in_training": overlap,
            "accuracy_inflated": leaky_acc,
        },
        "top_confusions_test": ev.top_confusions(y_te, model.predict(X_te)),
    }


def run_clinical() -> dict:
    clean = preprocess.clean_clinical(ingest.load_clinical())
    print(f"\n[B] Clinical dataset: {len(clean)} rows, {clean[config.TARGET_COL].nunique()} diagnoses")
    tr, va, te = split.stratified_split(clean)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (preprocess.split_xy(d) for d in (tr, va, te))
    X_all, y_all = preprocess.split_xy(clean)
    gender_all = X_all["Gender_M"].map({1: "M", 0: "F"})
    print(
        f"    gender x diagnosis: each diagnosis occurs in one gender only -> "
        f"{(pd.crosstab(y_all, gender_all) == 0).any(axis=1).sum()}/{y_all.nunique()} classes single-gender"
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    lr = train.baseline_models()["logistic_regression"]
    with_gender_cv = float(cross_val_score(lr, X_all, y_all, cv=skf).mean())

    feats = [c for c in X_all.columns if c not in config.CLINICAL_EXCLUDED_FEATURES]
    X_tr, X_va, X_te, X_all = X_tr[feats], X_va[feats], X_te[feats], X_all[feats]
    print(
        f"    excluded {config.CLINICAL_EXCLUDED_FEATURES} (label proxy); "
        f"LR CV5 with gender would be {with_gender_cv:.3f}"
    )
    results, fitted = benchmark("clinical", X_tr, y_tr, X_va, y_va, X_te, y_te, X_all, y_all)

    best = pick_best(results)
    model = fitted[best]
    pred = model.predict(X_te)
    # Bias audit on 5-fold out-of-fold predictions over all 800 patients:
    # the 120-row test set gives only ~60 per gender (+/-10 pt confidence interval).
    oof = cross_val_predict(train.baseline_models()[best], X_all, y_all, cv=skf)
    bias = {
        "gender": ev.subgroup_metrics(y_all, oof, gender_all).to_dict("records"),
        "age_band": ev.subgroup_metrics(y_all, oof, ev.age_band(X_all["Age"])).to_dict("records"),
    }
    for k, rows in bias.items():
        print(f"    bias[{k}]: " + "  ".join(f"{r['group']}: acc={r['accuracy']:.3f} (n={r['n']})" for r in rows))

    classes = list(model.classes_)
    ev.confusion_frame(y_te, pred, classes).to_csv(REPORTS / "confusion_clinical_baseline.csv")
    if best == "decision_tree":
        importances = dict(zip(X_tr.columns, model.feature_importances_.round(4), strict=True))
    else:
        coefs = np.abs(model.named_steps["clf"].coef_).mean(axis=0)
        importances = dict(zip(X_tr.columns, (coefs / coefs.sum()).round(4), strict=True))
    importances = dict(sorted(importances.items(), key=lambda kv: -kv[1]))
    train.save_model(
        model,
        config.MODEL_DIR_CLINICAL,
        {
            "model": best,
            "stage": "baseline",
            "features": list(X_tr.columns),
            "classes": classes,
            "test_metrics": {k: v for k, v in results[best]["test"].items() if k != "per_class_recall"},
        },
    )

    return {
        "dataset": {"rows": len(clean), "n_classes": len(classes), "split": [len(tr), len(va), len(te)]},
        "excluded_features": config.CLINICAL_EXCLUDED_FEATURES,
        "ablation_lr_cv5_with_gender": with_gender_cv,
        "models": results,
        "best_model": best,
        "bias_audit_oof_cv5": bias,
        "feature_importance": {k: float(v) for k, v in importances.items()},
        "top_confusions_test": ev.top_confusions(y_te, pred),
    }


def run_intents() -> dict:
    df = preprocess.clean_intents(ingest.load_intents())
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(pipe, df.text, df.intent, cv=skf, scoring="accuracy")
    print(f"\n[C] Intent router: {len(df)} samples, CV5 accuracy={scores.mean():.3f}±{scores.std():.3f}")
    return {"n_samples": len(df), "cv5_accuracy_mean": float(scores.mean()), "cv5_accuracy_std": float(scores.std())}


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    report = {"symptom_model": run_symptom(), "clinical_model": run_clinical(), "intent_router": run_intents()}
    out = REPORTS / "baseline_metrics.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
