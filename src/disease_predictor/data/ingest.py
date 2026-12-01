"""Load raw data packs and validate them against the expected schema."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from disease_predictor import config


class SchemaError(ValueError):
    """Raised when a raw file does not match the expected schema."""


def load_clinical(path: Path = config.CLINICAL_CSV, validate: bool = True) -> pd.DataFrame:
    """Load the client clinical CSV, optionally validating its schema."""
    df = pd.read_csv(path)
    if validate:
        validate_clinical(df)
    return df


def validate_clinical(df: pd.DataFrame) -> None:
    """Check columns, missing values, binary flags, categories and value ranges."""
    expected = {config.ID_COL, config.TARGET_COL, *config.FEATURE_COLS}
    missing = expected - set(df.columns)
    if missing:
        raise SchemaError(f"Missing columns: {sorted(missing)}")

    nulls = df[sorted(expected)].isna().sum()
    if nulls.any():
        raise SchemaError(f"Null values found: {nulls[nulls > 0].to_dict()}")

    for col in config.SYMPTOM_COLS:
        bad = ~df[col].isin([0, 1])
        if bad.any():
            raise SchemaError(f"{col} must be 0/1; {int(bad.sum())} invalid rows")

    bad_gender = ~df["Gender"].isin(config.VALID_GENDERS)
    if bad_gender.any():
        raise SchemaError(f"Unexpected Gender values: {set(df.loc[bad_gender, 'Gender'])}")

    for col, (lo, hi) in config.VALID_RANGES.items():
        out = ~df[col].between(lo, hi)
        if out.any():
            raise SchemaError(f"{col} outside [{lo}, {hi}] in {int(out.sum())} rows")

    if df[config.ID_COL].duplicated().any():
        raise SchemaError("Duplicate Patient_ID values")


def load_symptom_dataset(path: Path = config.SYMPTOM_TRAIN_CSV, validate: bool = True) -> pd.DataFrame:
    """Load the raw public symptom-disease CSV (run scripts/download_data.py first)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python scripts/download_data.py`")
    df = pd.read_csv(path)
    if validate:
        validate_symptom_dataset(df)
    return df


def validate_symptom_dataset(df: pd.DataFrame) -> None:
    """Every column except the label must be a 0/1 flag; label must be non-null."""
    target = config.SYMPTOM_TARGET_COL
    if target not in df.columns:
        raise SchemaError(f"Missing label column '{target}'")
    if df[target].isna().any():
        raise SchemaError("Null disease labels")
    symptoms = df.drop(columns=[target]).loc[:, lambda d: ~d.columns.str.startswith("Unnamed")]
    if not symptoms.isin([0, 1]).all().all():
        raise SchemaError("Symptom columns must contain only 0/1")


def load_intents(path: Path = config.INTENTS_JSON) -> pd.DataFrame:
    """Load labelled text samples as a DataFrame with text/intent/confidence."""
    with open(path, encoding="utf-8") as fh:
        records = json.load(fh)
    df = pd.DataFrame(records)
    required = {"text", "intent", "confidence"}
    if not required.issubset(df.columns):
        raise SchemaError(f"Intent samples need columns {required}")
    return df


@dataclass(frozen=True)
class AcceptanceCase:
    case_id: str
    input: str
    expected: str
    category: str


_TEST_LINE = re.compile(
    r"^(?P<id>TEST_\d+):\s*(?P<input>.*?)\s*\|\s*Expected:\s*'(?P<expected>.*?)'\s*"
    r"\|\s*Category:\s*(?P<category>\w+)\s*$"
)


def load_test_cases(path: Path = config.TEST_CASES_TXT) -> list[AcceptanceCase]:
    """Parse the client's acceptance test-case file into structured records."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = _TEST_LINE.match(line.strip())
        if m:
            raw_input = re.sub(r"^Input:\s*", "", m["input"]).strip("'")
            cases.append(AcceptanceCase(m["id"], raw_input, m["expected"], m["category"]))
    return cases
