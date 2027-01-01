"""Fairness metric and referral-budget tests."""

import numpy as np
import pandas as pd

from src.fairness.metrics import (
    adverse_impact_ratio,
    evaluate_fail_rule,
    global_referral_mask,
    group_referral_table,
    referral_count,
    tpr_gap,
)
from src.fairness.mitigate import (
    cap_referrals,
    equal_group_rate_mask,
    kamiran_calders_weights,
    reserved_group_share_mask,
)


def test_referral_count_uses_planned_capacity():
    assert referral_count(1119, 0.20) == 224
    assert referral_count(0, 0.20) == 0


def test_global_referral_mask_keeps_capacity_and_top_scores():
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.3])
    mask = global_referral_mask(scores, capacity=0.40)
    assert int(mask.sum()) == 2
    assert mask[1] and mask[3]


def test_group_referral_table_computes_tpr_on_labeled_positives():
    groups = pd.Series(["a", "a", "b", "b"])
    referred = np.array([True, False, True, True])
    y = np.array([1.0, 1.0, 0.0, 1.0])
    table = group_referral_table(groups, referred, y=y, min_n=1)
    tpr = dict(zip(table["group"], table["tpr"]))
    assert tpr["a"] == 0.5
    assert tpr["b"] == 1.0


def test_fail_rule_flags_group_tpr_shortfall():
    table = pd.DataFrame(
        {
            "group": ["keep", "short"],
            "n": [50, 50],
            "positives": [20, 20],
            "tpr": [0.60, 0.40],
            "referral_rate": [0.20, 0.20],
        }
    )
    result = evaluate_fail_rule(table, overall_tpr=0.55, tpr_gap_fail=0.10)
    assert result["passed"] is False
    assert result["failed_groups"] == ["short"]


def test_adverse_impact_and_tpr_gap():
    assert adverse_impact_ratio(pd.Series([0.10, 0.20])) == 0.5
    assert tpr_gap(pd.Series([0.2, 0.5])) == 0.3


def test_reweighing_weights_have_mean_one():
    y = pd.Series([0, 0, 1, 1, 1, 0])
    groups = pd.Series(["a", "a", "a", "b", "b", "b"])
    weights = kamiran_calders_weights(y, groups)
    assert np.isclose(weights.mean(), 1.0)
    assert len(weights) == 6


def test_equal_group_rate_and_capacity_cap():
    groups = pd.Series(["a"] * 10 + ["b"] * 10)
    scores = np.linspace(0, 1, 20)
    mask = equal_group_rate_mask(groups, scores, capacity=0.20)
    capped = cap_referrals(mask, scores, capacity=0.20)
    assert int(capped.sum()) == 4


def test_reserved_group_share_reviews_flagged_rows():
    flag = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.05, 0.9, 0.8, 0.7, 0.6, 0.5])
    mask = reserved_group_share_mask(flag, scores, capacity=0.40)
    assert int(mask.sum()) == 4
    assert mask[:5].sum() == 2
    assert mask[3] and mask[2]
