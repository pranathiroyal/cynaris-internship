"""Run the data pipeline: ingest -> validate -> preprocess -> split -> save.

Usage:
    python scripts/run_pipeline.py           # build data/processed/*
    python scripts/run_pipeline.py --audit   # also print the data audit summary
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from disease_predictor import config  # noqa: E402
from disease_predictor.data import ingest, preprocess, split  # noqa: E402


def audit(df) -> None:
    print("\n=== Clinical dataset audit ===")
    print(
        f"Shape: {df.shape}  missing: {int(df.isna().sum().sum())}  "
        f"duplicate rows: {int(df.drop(columns=config.ID_COL).duplicated().sum())}"
    )
    print("\nClass balance:\n", df[config.TARGET_COL].value_counts().to_string())
    print("\nRanges:")
    for col in config.NUMERIC_COLS:
        print(f"  {col:<14} {df[col].min():>6} - {df[col].max():<6}")
    means = df.groupby(config.TARGET_COL)[config.SYMPTOM_COLS + ["SpO2", "Glucose_mg_dL"]].mean()
    print("\nPer-class means:\n", means.round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="print audit summary")
    args = parser.parse_args()

    raw = ingest.load_clinical()
    print(f"[ingest] clinical rows={len(raw)} - schema OK")
    if args.audit:
        audit(raw)

    clean = preprocess.clean_clinical(raw)
    train, val, test = split.stratified_split(clean)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in {"train": train, "val": val, "test": test}.items():
        part.to_csv(config.PROCESSED_DIR / f"clinical_{name}.csv", index=False)
    print(f"[split] train={len(train)} val={len(val)} test={len(test)} -> {config.PROCESSED_DIR}")

    intents = preprocess.clean_intents(ingest.load_intents())
    intents.to_csv(config.PROCESSED_DIR / "intents.csv", index=False)
    print(f"[intents] {len(intents)} unique samples, {intents.intent.nunique()} intents")

    cases = ingest.load_test_cases()
    print(f"[test-cases] parsed {len(cases)} acceptance cases")

    if config.SYMPTOM_TRAIN_CSV.exists():
        print("[symptom-dataset] found - processed in Week 3")
    else:
        print(f"[symptom-dataset] not yet downloaded ({config.SYMPTOM_TRAIN_CSV}) - Week 3")


if __name__ == "__main__":
    main()
