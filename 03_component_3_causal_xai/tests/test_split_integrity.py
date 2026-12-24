"""The event-aware splits (08b) must be time-ordered and must not leak drives.

Rule from 08b: any drive with a positive label in a later split is removed
from every earlier split, so the model never trains on the run-up to a
failure it is later evaluated on.
"""

import pandas as pd
import pytest

from conftest import SPLIT_ROOT, require


HORIZONS = [7, 14, 30]

EXPECTED_MONTHS = {
    "train": {"2025-08", "2025-09"},
    "validation": {"2025-10"},
    "test": {"2025-11"},
}


def load(horizon, split):
    target = f"failure_within_{horizon}d"
    path = require(SPLIT_ROOT / f"{horizon}d" / f"{split}.parquet")
    df = pd.read_parquet(path, columns=["serial_number", "date", target])
    df["serial_number"] = df["serial_number"].astype(str)
    df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
    return df, target


@pytest.fixture(scope="module", params=HORIZONS, ids=lambda h: f"{h}d")
def splits(request):
    horizon = request.param
    return {s: load(horizon, s) for s in EXPECTED_MONTHS}


def positive_drives(df, target):
    return set(df.loc[df[target] == 1, "serial_number"])


def test_splits_cover_expected_months(splits):
    for split, (df, _) in splits.items():
        assert set(df["month"]) == EXPECTED_MONTHS[split], split


def test_splits_are_time_ordered(splits):
    train, _ = splits["train"]
    validation, _ = splits["validation"]
    test, _ = splits["test"]
    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()


def test_test_failures_absent_from_earlier_splits(splits):
    test, target = splits["test"]
    failing = positive_drives(test, target)
    assert failing, "test split has no failing drives"
    for split in ["train", "validation"]:
        df, _ = splits[split]
        leaked = failing & set(df["serial_number"])
        assert not leaked, f"{len(leaked)} test-failing drives appear in {split}"


def test_validation_failures_absent_from_train(splits):
    validation, target = splits["validation"]
    train, _ = splits["train"]
    leaked = positive_drives(validation, target) & set(train["serial_number"])
    assert not leaked, f"{len(leaked)} validation-failing drives appear in train"


def test_labels_are_binary(splits):
    for split, (df, target) in splits.items():
        assert set(df[target].unique()) <= {0, 1}, split
