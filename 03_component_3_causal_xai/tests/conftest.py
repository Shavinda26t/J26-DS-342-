"""Shared paths and helpers for the Component 3 tests.

Most tests check pipeline outputs. Data under data/ is git-ignored, so tests
that need it skip when it is missing. Tests on the committed API exports
always run.
"""

from pathlib import Path

import pytest


COMPONENT_ROOT = Path(__file__).resolve().parents[1]

DATASET_ID = "ST12000NM0008_Q3_Q4"

SPLIT_ROOT = COMPONENT_ROOT / "data" / "processed" / "splits" / DATASET_ID

MATCHED_ROOT = (
    COMPONENT_ROOT
    / "data"
    / "processed"
    / "causal_effect"
    / "matched_risksets_refined"
)

ATT_SUMMARY_FILE = (
    COMPONENT_ROOT
    / "results"
    / "causal_effect"
    / "matched_att"
    / "matched_att_effect_summary.csv"
)

EXPORT_ROOT = COMPONENT_ROOT / "results" / "api_exports"

TREATMENTS = ["treat_uncorrectable", "treat_reallocated", "treat_pending"]


def require(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"pipeline output not present: {path.relative_to(COMPONENT_ROOT)}")
    return path
