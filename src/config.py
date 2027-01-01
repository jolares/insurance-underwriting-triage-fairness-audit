"""Shared constants for the referral fairness audit.

Modeling constants come from the triage system under test. Fairness
fail rules are fixed here before the holdout bakeoff.
"""

import importlib.util

import pandas as pd

from src import TRIAGE_ROOT


def _load_triage_config():
    path = TRIAGE_ROOT / "src" / "config.py"
    spec = importlib.util.spec_from_file_location("_triage_config", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load triage config from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_triage = _load_triage_config()

DATA_EXTRACTED_AT = _triage.DATA_EXTRACTED_AT
PREDICTION_HORIZON_MONTHS = _triage.PREDICTION_HORIZON_MONTHS
TARGET_ATTRIBUTE = _triage.TARGET_ATTRIBUTE
DATA_RELATIVE_PATH = _triage.DATA_RELATIVE_PATH
MODEL_NAME = _triage.MODEL_NAME
REFERRAL_CAPACITY = _triage.REFERRAL_CAPACITY
RANDOM_STATE_SEED = _triage.RANDOM_STATE_SEED
SEARCH_ITERATIONS = _triage.SEARCH_ITERATIONS

SPLIT_DATE = pd.Timestamp("2024-01-01")

# Fairness audit. Fail rules are fixed before the holdout bakeoff.
MIN_SLICE_N = 40
MIN_SLICE_POSITIVES = 15
BOOTSTRAP_SAMPLES = 400
TPR_GAP_FAIL = 0.10
PRIMARY_AUDIT_GROUPS = ("industry", "state")
AUDIT_GROUPS = (
    "industry",
    "state",
    "revenue_quartile",
    "age_bin",
    "loss_runs_missing",
    "revenue_missing",
)
REPORTS_RELATIVE_PATH = "reports/fairness"
