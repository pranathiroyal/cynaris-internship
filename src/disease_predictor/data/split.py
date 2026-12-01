"""Reproducible stratified train / validation / test splitting."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from disease_predictor import config


def split_sizes(n: int, ratios: tuple[float, float, float] = config.SPLIT_RATIOS) -> tuple[int, int, int]:
    """Exact row counts for a split. Rounding leftovers go to train.

    >>> split_sizes(800)
    (560, 120, 120)
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1, got {ratios}")
    val = round(n * ratios[1])
    test = round(n * ratios[2])
    return n - val - test, val, test


def stratified_split(
    df: pd.DataFrame,
    target: str = config.TARGET_COL,
    ratios: tuple[float, float, float] = config.SPLIT_RATIOS,
    random_state: int = config.RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train/val/test, preserving class proportions."""
    _, n_val, n_test = split_sizes(len(df), ratios)
    train_val, test = train_test_split(df, test_size=n_test, stratify=df[target], random_state=random_state)
    train, val = train_test_split(train_val, test_size=n_val, stratify=train_val[target], random_state=random_state)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
