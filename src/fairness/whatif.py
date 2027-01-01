"""What-if probes: capacity, missingness, and similar-risk pairs."""

import numpy as np
import pandas as pd

from src.config import REFERRAL_CAPACITY
from src.evaluate import ranking_metrics
from src.fairness.metrics import (
    evaluate_fail_rule,
    global_referral_mask,
    group_referral_table,
    similar_risk_pair_gap,
)

RISK_MATCH_COLUMNS = [
    "safety_incidents",
    "prior_claim_count_5y",
    "hazard_grade",
    "years_in_business",
    "employee_count",
    "annual_revenue",
]


def _filled_risk_frame(frame):
    filled = frame.copy()
    for column in RISK_MATCH_COLUMNS:
        filled[column] = filled[column].fillna(filled[column].median())
    return filled


def capacity_sweep(y, scores, capacities=(0.10, 0.20, 0.30)):
    """Score ranking quality at several review budgets."""
    rows = []
    for capacity in capacities:
        metrics = ranking_metrics(y, scores, capacity=capacity)
        metrics["capacity"] = capacity
        rows.append(metrics)
    return rows


def missingness_probe(frame, scores, y, capacity=REFERRAL_CAPACITY):
    """Compare referral and TPR for complete vs incomplete loss-run files."""
    referred = global_referral_mask(scores, capacity)
    work = frame.copy()
    work["referred"] = referred
    work["score"] = scores
    work["y"] = np.asarray(y, dtype=float)
    rows = []
    for flag, part in work.groupby(work["prior_claim_count_5y"].isna()):
        labeled = part.loc[part["y"].notna()]
        positives = labeled.loc[labeled["y"] > 0]
        rows.append(
            {
                "loss_runs_missing": bool(flag),
                "n": int(len(part)),
                "referral_rate": float(part["referred"].mean()),
                "mean_score": float(part["score"].mean()),
                "labeled_n": int(len(labeled)),
                "tpr": float(positives["referred"].mean()) if len(positives) else float("nan"),
                "claim_rate": float(labeled["y"].mean()) if len(labeled) else float("nan"),
            }
        )
    return rows


def group_whatif(frame, scores, y, group_col, capacity=REFERRAL_CAPACITY):
    """Run slice metrics, the fail rule, and similar-risk pairs for one group."""
    referred = global_referral_mask(scores, capacity)
    table = group_referral_table(frame[group_col], referred, y=y, scores=scores)
    labeled = pd.Series(y).notna().to_numpy()
    overall_tpr = float("nan")
    if labeled.any():
        y_lab = np.asarray(y, dtype=float)[labeled]
        referred_lab = referred[labeled]
        positives = y_lab > 0
        overall_tpr = float(referred_lab[positives].mean()) if positives.any() else float("nan")
    fail = evaluate_fail_rule(table, overall_tpr)
    match_frame = _filled_risk_frame(frame)
    match_frame["score"] = scores
    match_frame["referred"] = referred
    pairs = similar_risk_pair_gap(
        match_frame,
        "score",
        group_col,
        "referred",
        RISK_MATCH_COLUMNS,
    )
    return {
        "group": group_col,
        "table": table,
        "fail_rule": fail,
        "similar_risk_pairs": pairs,
        "overall_tpr": overall_tpr,
    }
