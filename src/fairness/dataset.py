"""Load the extract, build point-in-time labels, and freeze the holdout split."""

import pandas as pd

from src import TRIAGE_ROOT
from src.config import DATA_EXTRACTED_AT, SPLIT_DATE
from src.data import (
    assert_claims_data_integrity,
    get_raw_data_dir,
    load_raw_data_tables,
)
from src.labels import build_dataset


def reporting_delay_days(claims):
    """Return the maximum observed claim reporting lag in days.

    Raises ValueError if any claim is reported before it occurred.
    """
    lag = (claims["reported_at"] - claims["occurred_at"]).dt.days
    if (lag < 0).any():
        raise ValueError("Claims contain a report date before the occurrence date")
    return int(lag.max())


def load_audit_dataset(data_dir=None):
    """Return the labeled modeling table and the reporting-lag used to build it.

    Features stay point-in-time. Labels exist only for mature bound policies.
    """
    data_dir = data_dir or get_raw_data_dir(start=TRIAGE_ROOT)
    applications, claims = load_raw_data_tables(data_dir)
    assert_claims_data_integrity(applications, claims)
    claims = claims.loc[claims["reported_at"] <= DATA_EXTRACTED_AT].copy()
    max_lag = reporting_delay_days(claims)
    dataset = build_dataset(
        applications,
        claims,
        max_reporting_delay_days=max_lag,
    )
    return dataset, max_lag


def split_labeled(dataset, split_date=SPLIT_DATE):
    """Split mature labeled rows into train and holdout by submission date.

    Returns `(train_df, test_df, y_train, y_test)`. Both frames keep the
    original dataset columns, including audit fields.
    """
    labeled = dataset.loc[dataset["label_available"]].sort_values("submitted_at")
    train_df = labeled.loc[labeled["submitted_at"] < split_date].copy()
    test_df = labeled.loc[labeled["submitted_at"] >= split_date].copy()
    if train_df.empty or test_df.empty:
        raise ValueError("Time split produced an empty train or test set")
    y_train = train_df["target"].astype(int)
    y_test = test_df["target"].astype(int)
    return train_df, test_df, y_train, y_test


def later_queue(dataset, split_date=SPLIT_DATE):
    """Return every submission on or after `split_date`, labeled or not."""
    return dataset.loc[dataset["submitted_at"] >= split_date].copy()
