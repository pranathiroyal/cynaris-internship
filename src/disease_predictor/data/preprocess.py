"""Cleaning and feature preparation shared by training and serving."""

from __future__ import annotations

import re

import pandas as pd

from disease_predictor import config


def clean_clinical(df: pd.DataFrame) -> pd.DataFrame:
    """Return model-ready clinical data: features + target, IDs dropped.

    Gender is encoded as ``Gender_M`` (1 = male) so tree models and SHAP
    see a single numeric column.
    """
    out = df.drop(columns=[config.ID_COL]).drop_duplicates().copy()
    out["Gender_M"] = (out.pop("Gender") == "M").astype(int)
    return out.reset_index(drop=True)


def split_xy(df: pd.DataFrame, target: str = config.TARGET_COL) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features and target."""
    return df.drop(columns=[target]), df[target]


def clean_intents(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise text and drop duplicate samples (keeps highest confidence)."""
    out = df.copy()
    out["text"] = out["text"].str.strip().str.lower()
    out = out.sort_values("confidence", ascending=False).drop_duplicates("text")
    return out.reset_index(drop=True)


def normalise_symptom_name(name: str) -> str:
    """'spotting_ urination' -> 'spotting_urination'; 'Skin Rash' -> 'skin_rash'."""
    name = re.sub(r"\s*_\s*", "_", name.strip().lower())
    return re.sub(r"\s+", "_", name)


def clean_symptom_dataset(df: pd.DataFrame, dedupe: bool = True) -> pd.DataFrame:
    """Prepare the public 132-symptom dataset (applied identically to train & test).

    1. Drop the empty trailing ``Unnamed: 133`` column.
    2. ``fluid_overload`` is all-zero; the real values are in ``fluid_overload.1``
       -> keep the latter under the clean name (131 symptoms remain).
    3. Normalise symptom names and fix misspelt disease labels.
    4. De-duplicate: 4,920 raw rows collapse to 304 unique profiles. Splitting
       *before* this would leak identical rows into the test set.
    """
    target = config.SYMPTOM_TARGET_COL
    out = df.loc[:, ~df.columns.str.startswith("Unnamed")].copy()
    if "fluid_overload.1" in out.columns:
        out = out.drop(columns=["fluid_overload"]).rename(columns={"fluid_overload.1": "fluid_overload"})
    out.columns = [c if c == target else normalise_symptom_name(c) for c in out.columns]
    if out.columns.duplicated().any():
        raise ValueError(f"Duplicate symptom names after normalising: {out.columns[out.columns.duplicated()].tolist()}")
    out[target] = out[target].str.strip().replace(config.DISEASE_NAME_FIXES)
    if dedupe:
        out = out.drop_duplicates()
    return out.reset_index(drop=True)
