"""Measurement helpers for the fairness audit."""

import pandas as pd

from src.fairness.dataset import load_audit_dataset, split_labeled
from src.fairness.measure import add_audit_columns, slice_inventory


def test_audit_columns_use_training_revenue_edges_on_later_rows():
    train = pd.DataFrame(
        {
            "annual_revenue": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            "prior_claim_count_5y": [0, 1, None, 2, 0, 1, 0, 3],
            "years_in_business": [1, 4, 8, 12, 25, 3, 6, 15],
        }
    )
    train_audit, state = add_audit_columns(train)
    later = train.copy()
    later.loc[0, "annual_revenue"] = None
    later_audit, _ = add_audit_columns(later, revenue_edges=state["revenue_edges"])
    assert train_audit["revenue_quartile"].notna().all()
    assert later_audit.loc[0, "revenue_quartile"] == "<missing>"
    assert later_audit.loc[2, "loss_runs_missing"] == 1


def test_slice_inventory_keeps_decline_and_claim_rates():
    frame = pd.DataFrame(
        {
            "industry": ["Retail", "Retail", "Construction"],
            "status": ["bound", "declined", "bound"],
            "label_available": [True, False, True],
            "referred_for_review": [0, 1, 1],
            "prior_claim_count_5y": [1.0, None, 0.0],
            "annual_revenue": [1.0, 2.0, 3.0],
            "target": [0, pd.NA, 1],
        }
    )
    inventory = slice_inventory(frame, "industry")
    retail = inventory.loc[inventory["group"].eq("Retail")].iloc[0]
    assert retail["n"] == 2
    assert retail["decline_rate"] == 0.5
    assert retail["claim_rate"] == 0.0


def test_time_split_matches_notebook_holdout_years():
    dataset, max_lag = load_audit_dataset()
    train_df, test_df, y_train, y_test = split_labeled(dataset)
    assert max_lag == 84
    assert train_df["submitted_at"].max() < pd.Timestamp("2024-01-01")
    assert test_df["submitted_at"].min() >= pd.Timestamp("2024-01-01")
    assert len(train_df) == 3378
    assert len(test_df) == 1119
    assert set(y_train.unique()) <= {0, 1}
    assert set(y_test.unique()) <= {0, 1}
