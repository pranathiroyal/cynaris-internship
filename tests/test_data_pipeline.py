"""Week 1 tests: ingestion, schema validation, preprocessing and splitting."""

import pandas as pd
import pytest

from disease_predictor import config
from disease_predictor.data import ingest, preprocess, split


@pytest.fixture(scope="module")
def clinical():
    return ingest.load_clinical()


def test_clinical_loads_with_expected_shape(clinical):
    assert clinical.shape == (800, 17)
    assert clinical[config.TARGET_COL].nunique() == 8


def test_validation_rejects_missing_column(clinical):
    with pytest.raises(ingest.SchemaError, match="Missing columns"):
        ingest.validate_clinical(clinical.drop(columns=["SpO2"]))


def test_validation_rejects_non_binary_symptom(clinical):
    bad = clinical.copy()
    bad.loc[0, "Fever"] = 2
    with pytest.raises(ingest.SchemaError, match="Fever"):
        ingest.validate_clinical(bad)


def test_validation_rejects_impossible_vital(clinical):
    bad = clinical.copy()
    bad.loc[0, "SpO2"] = 140
    with pytest.raises(ingest.SchemaError, match="SpO2"):
        ingest.validate_clinical(bad)


def test_clean_clinical_drops_id_and_encodes_gender(clinical):
    clean = preprocess.clean_clinical(clinical)
    assert config.ID_COL not in clean.columns
    assert "Gender" not in clean.columns
    assert set(clean["Gender_M"].unique()) == {0, 1}
    X, y = preprocess.split_xy(clean)
    assert config.TARGET_COL not in X.columns and len(X) == len(y)


def test_split_sizes_match_test_case_9():
    # TEST_9: 70:15:15 on 800 records -> 560 / 120 / 120
    assert split.split_sizes(800) == (560, 120, 120)


def test_split_sizes_rejects_bad_ratios():
    with pytest.raises(ValueError):
        split.split_sizes(100, (0.5, 0.3, 0.3))


def test_stratified_split_is_disjoint_and_balanced(clinical):
    clean = preprocess.clean_clinical(clinical)
    train, val, test = split.stratified_split(clean)
    assert (len(train), len(val), len(test)) == (560, 120, 120)
    # every class present in every split, in equal proportion (balanced data)
    for part in (val, test):
        counts = part[config.TARGET_COL].value_counts()
        assert len(counts) == 8 and counts.max() - counts.min() <= 1
    # rows are not shared between splits
    key = lambda d: set(map(tuple, d.drop(columns=config.TARGET_COL).values))  # noqa: E731
    assert not key(train) & key(test) and not key(val) & key(test)


def test_split_is_reproducible(clinical):
    clean = preprocess.clean_clinical(clinical)
    a = split.stratified_split(clean)[2]
    b = split.stratified_split(clean)[2]
    pd.testing.assert_frame_equal(a, b)


def test_intents_deduplicated():
    raw = ingest.load_intents()
    clean = preprocess.clean_intents(raw)
    assert len(raw) == 42 and len(clean) == 40
    assert clean["text"].is_unique


def test_acceptance_cases_parsed():
    cases = ingest.load_test_cases()
    assert [c.case_id for c in cases] == [f"TEST_{i}" for i in range(1, 11)]
    assert cases[8].expected == "train:560, val:120, test:120 records"
    assert cases[0].category == "healthcare_triage"
