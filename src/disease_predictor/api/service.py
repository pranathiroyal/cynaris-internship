"""Prediction service: loads models once and turns requests into explained predictions.

Shared by the FastAPI app and the Streamlit UI (local mode), so both give identical answers.
"""

from __future__ import annotations

import difflib
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from disease_predictor import config
from disease_predictor.data.preprocess import normalise_symptom_name
from disease_predictor.explain.shap_explainer import ShapExplainer
from disease_predictor.models import clinical_rules as cr
from disease_predictor.models import train

# Request field -> clinical model feature.
CLINICAL_FIELD_MAP = {
    "age": "Age",
    "fever": "Fever",
    "cough": "Cough",
    "fatigue": "Fatigue",
    "breathlessness": "Breathlessness",
    "chest_pain": "Chest_Pain",
    "nausea": "Nausea",
    "headache": "Headache",
    "bmi": "BMI",
    "bp_systolic": "BP_Systolic",
    "bp_diastolic": "BP_Diastolic",
    "spo2": "SpO2",
    "glucose_mg_dl": "Glucose_mg_dL",
    "hba1c": "HbA1c",
}


class UnknownSymptomError(ValueError):
    def __init__(self, unknown: dict[str, list[str]]):
        self.unknown = unknown
        super().__init__(f"Unknown symptoms: {unknown}")


class _LoadedModel:
    def __init__(self, directory: Path):
        self.model, self.meta = train.load_model(directory)
        if hasattr(self.model, "n_jobs"):
            self.model.set_params(n_jobs=1)  # concurrency comes from the server, not from each request
        self.features: list[str] = self.meta["features"]
        self.classes: list[str] = self.meta["classes"]
        background = pd.DataFrame(np.zeros((1, len(self.features))), columns=self.features)
        self.explainer = ShapExplainer(self.model, background)
        self.fast_path = self._verify_fast_path()

    def _verify_fast_path(self) -> bool:
        """Use shap's compiled tree ensemble for probabilities if it matches sklearn exactly.

        sklearn's RandomForest.predict_proba on ONE row costs 15-45 ms (per-tree Python
        overhead); shap's compiled copy of the same trees takes ~0.03 ms. Checked on 200
        random in-range rows at startup - any mismatch falls back to sklearn.
        """
        if not (self.explainer.is_tree and hasattr(self.model, "estimators_")):
            return False  # only Random Forest outputs probabilities directly
        rng = np.random.default_rng(0)
        ranges = self.meta.get("feature_ranges") or {f: [0, 1] for f in self.features}
        lo, hi = np.array([ranges[f] for f in self.features], dtype=float).T
        X = rng.uniform(lo, hi, size=(200, len(self.features)))
        X[:, hi - lo == 1] = np.round(X[:, hi - lo == 1])  # binary flags
        X_df = pd.DataFrame(X, columns=self.features)
        fast = self.explainer._explainer.model.predict(X)
        return bool(np.allclose(fast, self.model.predict_proba(X_df), atol=1e-9))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.fast_path:
            return self.explainer._explainer.model.predict(X.to_numpy(dtype=float))[0]
        return self.model.predict_proba(X)[0]


def _models_root() -> Path:
    return Path(os.environ.get("DISEASE_MODELS_DIR", config.MODEL_DIR_SYMPTOM.parent))


def _missing_models(root: Path) -> list[str]:
    return [n for n in ("symptom", "clinical") if not (root / n / "model.joblib").exists()]


def ensure_models(models_root: Path | None = None) -> Path:
    """First-start bootstrap for fresh deployments (e.g. Streamlit Community Cloud).

    If the serving models are missing: download the public dataset (if needed) and
    retrain the Week 6 selected configurations (~10 s). No-op when models exist.
    """
    root = Path(models_root) if models_root else _models_root()
    if _missing_models(root):
        from disease_predictor.data.download import download_symptom_dataset

        download_symptom_dataset()
        train.train_final_models(root)
    return root


class PredictionService:
    def __init__(self, models_root: Path | None = None):
        root = Path(models_root) if models_root else _models_root()
        missing = _missing_models(root)
        if missing:
            raise FileNotFoundError(
                f"Missing models {missing} in {root}. Run `python scripts/train_final.py` "
                "(or scripts/run_experiments.py) first."
            )
        self.symptom = _LoadedModel(root / "symptom")
        self.clinical = _LoadedModel(root / "clinical")
        self._vocab = set(self.symptom.features)

    # ── metadata ──────────────────────────────────────────────────────────
    @property
    def symptoms(self) -> list[str]:
        return sorted(self.symptom.features)

    def model_info(self) -> dict:
        def info(m: _LoadedModel) -> dict:
            keep = ("model", "params", "stage", "trained_on", "selected_run", "test_metrics", "excluded_features")
            return {k: m.meta[k] for k in keep if k in m.meta} | {
                "n_features": len(m.features),
                "n_classes": len(m.classes),
            }

        return {"symptom_model": info(self.symptom), "clinical_model": info(self.clinical)}

    # ── helpers ───────────────────────────────────────────────────────────
    def normalise_symptoms(self, raw: list[str]) -> list[str]:
        """Map user strings to vocabulary names; raise with suggestions for unknown ones."""
        known, unknown = [], {}
        for s in raw:
            name = normalise_symptom_name(s)
            if name in self._vocab:
                if name not in known:
                    known.append(name)
            else:
                unknown[s] = difflib.get_close_matches(name, self.symptom.features, n=3, cutoff=0.6)
        if unknown:
            raise UnknownSymptomError(unknown)
        return known

    @staticmethod
    def _top_k(model: _LoadedModel, proba: np.ndarray, k: int) -> list[dict]:
        order = np.argsort(-proba)[:k]
        return [{"disease": model.classes[i], "probability": round(float(proba[i]), 4)} for i in order]

    @staticmethod
    def _explain(
        model: _LoadedModel, X: pd.DataFrame, proba: np.ndarray, target: str, top_n: int = 5, present_only: bool = False
    ) -> dict:
        res = model.explainer.explain(X, top_n=len(model.features), target_class=target, proba=proba)
        contribs = res["contributions"]
        if present_only:  # symptom model: explain with symptoms the patient actually has
            contribs = [c for c in contribs if c["value"] != 0] or contribs
        return {
            "explained_class": target,
            "units": res["units"],
            "contributions": [{**c, "shap_value": round(c["shap_value"], 4)} for c in contribs[:top_n]],
        }

    @staticmethod
    def _triage(a: cr.Assessment, empty_label: str = "healthy") -> dict:
        return {
            "action": a.action,
            "classification": a.classification if a.findings else empty_label,
            "findings": [asdict(f) for f in a.findings],
        }

    # ── predictions ───────────────────────────────────────────────────────
    def predict_symptoms(self, symptoms: list[str], top_k: int = 3, explain: bool = True) -> dict:
        names = self.normalise_symptoms(symptoms)
        X = pd.DataFrame([[1 if f in names else 0 for f in self.symptom.features]], columns=self.symptom.features)
        proba = self.symptom.predict_proba(X)
        preds = self._top_k(self.symptom, proba, top_k)
        warnings = []
        if len(names) < 3:
            warnings.append("Fewer than 3 symptoms given - predictions are less reliable; add more if possible.")
        if preds[0]["probability"] < 0.3:
            warnings.append("Low confidence - symptoms do not match one disease clearly. Consider the top-3 list.")
        return {
            "model": "symptom_checker_41_diseases",
            "predictions": preds,
            "explanation": (
                self._explain(self.symptom, X, proba, preds[0]["disease"], present_only=True) if explain else None
            ),
            "triage": self._triage(cr.assess_symptoms(names), empty_label="no_red_flags"),
            "warnings": warnings,
            "recognised_symptoms": names,
        }

    def predict_clinical(self, fields: dict, top_k: int = 3, explain: bool = True) -> dict:
        row = {feat: float(fields[key]) for key, feat in CLINICAL_FIELD_MAP.items()}
        X = pd.DataFrame([[row[f] for f in self.clinical.features]], columns=self.clinical.features)
        proba = self.clinical.predict_proba(X)
        preds = self._top_k(self.clinical, proba, top_k)

        warnings = []
        for feat, (lo, hi) in self.clinical.meta.get("feature_ranges", {}).items():
            v = row.get(feat)
            if v is not None and not lo <= v <= hi:
                warnings.append(
                    f"{feat}={v:g} is outside the training range [{lo:g}, {hi:g}]; "
                    "model output is less reliable - see triage rules."
                )

        rules_input = {
            "age": fields["age"],
            "gender": fields.get("gender"),
            "spo2": fields["spo2"],
            "fever": fields["fever"],
            "cough": fields["cough"],
            "breathlessness": fields["breathlessness"],
            "bp_systolic": fields["bp_systolic"],
            "bp_diastolic": fields["bp_diastolic"],
            "glucose": fields["glucose_mg_dl"],
            "hba1c": fields["hba1c"],
        }
        if fields.get("haemoglobin") is not None:
            rules_input["haemoglobin"] = fields["haemoglobin"]
        assessment = cr.assess(rules_input)
        if preds[0]["disease"] == "Healthy" and assessment.findings:
            flagged = ", ".join(f.label for f in assessment.findings)
            warnings.append(
                f"Model predicts Healthy but guideline rules flagged: {flagged}. "
                "Follow the triage action - the rules take precedence."
            )
        return {
            "model": "clinical_vitals_8_diagnoses",
            "predictions": preds,
            "explanation": self._explain(self.clinical, X, proba, preds[0]["disease"]) if explain else None,
            "triage": self._triage(assessment),
            "warnings": warnings,
        }

    def triage_text(self, text: str) -> dict:
        parsed = cr.parse_patient_text(text)
        return {"parsed": parsed, "triage": self._triage(cr.assess(parsed))}
