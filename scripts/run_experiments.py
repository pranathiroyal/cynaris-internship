"""Week 6: hyperparameter experiments with MLflow tracking, SHAP, best-config report.

For each dataset (symptom / clinical):
  1. Same stratified 70/15/15 split as the Week 3 baseline (seed 42).
  2. Every configuration in experiments.py -> 5-fold CV on train+val
     (+ validation-split metrics), logged as one MLflow run.
  3. Best configuration = highest selection score (see experiments.py).
  4. Best config and the Week-3 baseline config (LR, C=1) are refit on
     train+val and scored ONCE on the untouched test set.
  5. Best model saved to models/<dataset>/ with SHAP figures + explanations.

Usage:
    python scripts/run_experiments.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse the runs
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import logging  # noqa: E402

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402

from disease_predictor import config, viz  # noqa: E402
from disease_predictor.data import ingest, preprocess, split  # noqa: E402
from disease_predictor.explain.shap_explainer import ShapExplainer  # noqa: E402
from disease_predictor.models import evaluate as ev  # noqa: E402
from disease_predictor.models import experiments as exp  # noqa: E402
from disease_predictor.models import train  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.ERROR)
BASELINE_CONFIG = ("logistic_regression", {"C": 1.0})
DROPOUT_SEEDS = range(5)


def setup_mlflow(name: str) -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=config.MLFLOW_ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(name)


def run_name(family: str, i: int) -> str:
    short = {"logistic_regression": "LR", "random_forest": "RF", "hist_gradient_boosting": "HGB"}[family]
    return f"{short}-{i}"


def test_dropout(model, X_te, y_te) -> dict:
    """Test-set accuracy / top-3 with 50% symptoms removed, averaged over 5 random draws."""
    accs, top3s = [], []
    for s in DROPOUT_SEEDS:
        X_d = ev.drop_symptoms(X_te, 0.5, random_state=s)
        m = ev.classification_metrics(y_te, model.predict(X_d), model.predict_proba(X_d), list(model.classes_))
        accs.append(m["accuracy"])
        top3s.append(m["top3_accuracy"])
    return {"dropout50_accuracy": float(np.mean(accs)), "dropout50_top3_accuracy": float(np.mean(top3s))}


def run_dataset(
    name: str, df: pd.DataFrame, target: str, grid, robust: bool, drop_cols: list[str], model_dir: Path
) -> dict:
    print(f"\n=== {name}: {len(df)} rows, {df[target].nunique()} classes ===")
    setup_mlflow(f"disease-prediction-{name}")
    tr, va, te = split.stratified_split(df, target=target)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = (preprocess.split_xy(d, target) for d in (tr, va, te))
    X_tr, X_va, X_te = (X.drop(columns=drop_cols) for X in (X_tr, X_va, X_te))
    X_tv, y_tv = pd.concat([X_tr, X_va]), pd.concat([y_tr, y_va])

    counters: dict[str, int] = {}
    rows = []
    for family, params in grid:
        counters[family] = counters.get(family, 0) + 1
        rname = run_name(family, counters[family])
        with mlflow.start_run(run_name=rname):
            t0 = time.perf_counter()
            cv = exp.cv_evaluate(exp.build_model(family, params), X_tv, y_tv, dropout=0.5 if robust else None)
            model = train.train_primary(family, params, X_tr, y_tr)
            fit_s = time.perf_counter() - t0
            val = ev.classification_metrics(y_va, model.predict(X_va), model.predict_proba(X_va), list(model.classes_))
            score = exp.selection_score(cv, robust)
            mlflow.set_tags({"dataset": name, "family": family, "stage": "tuning"})
            mlflow.log_params(
                {"family": family, **params, "n_features": X_tr.shape[1], "n_train_val": len(X_tv), "cv_folds": 5}
            )
            metrics = {
                **cv,
                "val_accuracy": val["accuracy"],
                "val_macro_f1": val["macro_f1"],
                "val_top3_accuracy": val["top3_accuracy"],
                "val_roc_auc": val["roc_auc_ovr_macro"],
                "selection_score": score,
                "train_seconds": fit_s,
            }
            mlflow.log_metrics(metrics)
            rows.append({"run_name": rname, "family": family, "params": json.dumps(params), **metrics})
            print(
                f"  {rname:<6} {family:<24} score={score:.4f}  cv_acc={cv['cv_accuracy']:.3f}"
                + (f"  cv_drop50_acc={cv['cv_dropout_accuracy']:.3f}" if robust else "")
                + f"  val_acc={val['accuracy']:.3f}  ({fit_s:.1f}s)"
            )

    runs = pd.DataFrame(rows)
    # Tie-break on CV accuracy, then the simpler/faster model (lower train time).
    runs = runs.sort_values(
        ["selection_score", "cv_accuracy", "train_seconds"], ascending=[False, False, True]
    ).reset_index(drop=True)
    best = runs.iloc[0]
    best_family, best_params = best.family, json.loads(best.params)
    print(f"  -> best: {best.run_name} {best_family} {best_params}")

    # Final evaluation on the untouched test set: best vs baseline config, both refit on train+val.
    final = {}
    for label, (fam, params) in {"best": (best_family, best_params), "baseline_lr": BASELINE_CONFIG}.items():
        m = train.train_primary(fam, params, X_tv, y_tv)
        res = ev.classification_metrics(y_te, m.predict(X_te), m.predict_proba(X_te), list(m.classes_))
        if robust:
            res.update(test_dropout(m, X_te, y_te))
        final[label] = {"family": fam, "params": params, "model": m, "test": res}
        print(
            f"  TEST {label:<12} acc={res['accuracy']:.3f} f1={res['macro_f1']:.3f} "
            f"top3={res['top3_accuracy']:.3f} auc={res['roc_auc_ovr_macro']:.3f}"
            + (
                f" drop50_acc={res['dropout50_accuracy']:.3f} drop50_top3={res['dropout50_top3_accuracy']:.3f}"
                if robust
                else ""
            )
        )

    model = final["best"]["model"]
    classes = list(model.classes_)
    figs = config.FIGURES_DIR

    # SHAP: global importance, per-class drivers and one worked example.
    explainer = ShapExplainer(model, X_tv)
    importance = explainer.global_importance(X_te)
    per_class = explainer.class_importance(X_te, y_te)
    example = explainer.explain(X_te.iloc[[0]], top_n=5)
    example["true_class"] = y_te.iloc[0]
    shap_png = viz.shap_importance_chart(
        importance, f"{name.title()} model - what drives predictions (SHAP)", figs / f"shap_global_{name}.png"
    )
    cmp_png = viz.config_comparison_chart(
        runs, "selection_score", f"{name.title()} model - configuration comparison", figs / f"experiments_{name}.png"
    )
    cm_path = config.REPORTS_DIR / f"confusion_{name}_best.csv"
    ev.confusion_frame(y_te, model.predict(X_te), classes).to_csv(cm_path)

    test_metrics = {k: v for k, v in final["best"]["test"].items() if k != "per_class_recall"}
    with mlflow.start_run(run_name=f"FINAL-{best.run_name}"):
        mlflow.set_tags({"dataset": name, "family": best_family, "stage": "final", "selected_from": best.run_name})
        mlflow.log_params({"family": best_family, **best_params, "trained_on": "train+val"})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if isinstance(v, float)})
        for p in (shap_png, cmp_png, cm_path):
            mlflow.log_artifact(str(p))
        model_path = train.save_model(
            model,
            model_dir,
            {
                "model": best_family,
                "params": best_params,
                "stage": "primary",
                "selected_run": best.run_name,
                "trained_on": "train+val",
                "features": list(X_tv.columns),
                "classes": classes,
                "excluded_features": drop_cols,
                "feature_ranges": train.feature_ranges(X_tv),
                "shap_units": explainer.units,
                "test_metrics": test_metrics,
            },
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(model_dir / "metadata.json"))

    out = {
        "selection_metric": "mean(cv_macro_f1, cv_dropout_macro_f1)" if robust else "cv_macro_f1",
        "n_configs": len(runs),
        "best_run": best.run_name,
        "best_family": best_family,
        "best_params": best_params,
        "runs": runs.to_dict("records"),
        "test": {k: {"family": v["family"], "params": v["params"], **v["test"]} for k, v in final.items()},
        "shap_global_top10": importance.head(10).round(4).to_dict(),
        "shap_top3_per_class": per_class,
        "shap_example": example,
        "top_confusions_test": ev.top_confusions(y_te, model.predict(X_te)),
    }
    if not robust:  # clinical: bias audit on out-of-fold predictions over all rows
        X_all = pd.concat([X_tv, X_te])
        y_all = pd.concat([y_tv, y_te])
        # Rows are concatenated in train, val, test order; _gender_series uses the same order.
        oof = cross_val_predict(
            exp.build_model(best_family, best_params),
            X_all,
            y_all,
            cv=StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE),
        )
        out["bias_audit_oof_cv5"] = {
            "gender": ev.subgroup_metrics(y_all, oof, _gender_series(tr, va, te)).to_dict("records"),
            "age_band": ev.subgroup_metrics(y_all, oof, ev.age_band(X_all["Age"])).to_dict("records"),
        }
        for k, rs in out["bias_audit_oof_cv5"].items():
            print(f"  bias[{k}] " + "  ".join(f"{r['group']}={r['accuracy']:.3f}" for r in rs))
    runs.to_csv(config.REPORTS_DIR / f"experiments_{name}.csv", index=False)
    return out


def _gender_series(tr, va, te) -> pd.Series:
    g = pd.concat([tr["Gender_M"], va["Gender_M"], te["Gender_M"]]).reset_index(drop=True)
    return g.map({1: "M", 0: "F"})


def main() -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    symptom = preprocess.clean_symptom_dataset(ingest.load_symptom_dataset())
    clinical = preprocess.clean_clinical(ingest.load_clinical())
    results = {
        "symptom_model": run_dataset(
            "symptom",
            symptom,
            config.SYMPTOM_TARGET_COL,
            exp.SYMPTOM_GRID,
            robust=True,
            drop_cols=[],
            model_dir=config.MODEL_DIR_SYMPTOM,
        ),
        "clinical_model": run_dataset(
            "clinical",
            clinical,
            config.TARGET_COL,
            exp.CLINICAL_GRID,
            robust=False,
            drop_cols=config.CLINICAL_EXCLUDED_FEATURES,
            model_dir=config.MODEL_DIR_CLINICAL,
        ),
    }
    out = config.REPORTS_DIR / "experiment_results.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
