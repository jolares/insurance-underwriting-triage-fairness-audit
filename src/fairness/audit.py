"""End-to-end referral fairness audit and policy bakeoff."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    AUDIT_GROUPS,
    PRIMARY_AUDIT_GROUPS,
    REFERRAL_CAPACITY,
    REPORTS_RELATIVE_PATH,
    SPLIT_DATE,
)
from src.evaluate import ranking_metrics, score_report
from src.fairness.dataset import later_queue, load_audit_dataset, split_labeled
from src.fairness.measure import add_audit_columns, proxy_reconstruction_auc, selection_table, slice_inventory
from src.fairness.metrics import (
    bootstrap_gap,
    evaluate_fail_rule,
    global_referral_mask,
    group_calibration_table,
    group_referral_table,
)
from src.fairness.mitigate import (
    apply_group_thresholds,
    cap_referrals,
    equal_group_rate_mask,
    fit_equal_opportunity_thresholds,
    reserved_group_share_mask,
    risk_proportional_mask,
)
from src.fairness.ranker import (
    score_ranker,
    train_frozen_ranker,
    train_reweighted_ranker,
    transformed_features,
)
from src.fairness.whatif import capacity_sweep, group_whatif, missingness_probe
from src.features import build_features


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, pd.DataFrame):
        return _jsonable(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _jsonable(value.to_dict())
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _overall_tpr(y, referred):
    y = np.asarray(y, dtype=float)
    referred = np.asarray(referred).astype(bool)
    labeled = ~np.isnan(y)
    positives = labeled & (y > 0)
    if not positives.any():
        return float("nan")
    return float(referred[positives].mean())


def _policy_report(name, queue, scores, referred, labeled_mask):
    y_queue = queue["target"].astype(float).to_numpy()
    y_queue = np.where(labeled_mask, y_queue, np.nan)
    labeled = queue.loc[labeled_mask]
    y_labeled = labeled["target"].astype(int)
    scores_labeled = np.asarray(scores)[labeled_mask]
    referred_labeled = np.asarray(referred)[labeled_mask]
    ranking = ranking_metrics(y_labeled, scores_labeled)
    # Ranking metrics rebuild top-k from scores. Policy lift uses the actual mask.
    labeled_referred_n = int(referred_labeled.sum())
    precision = (
        float(y_labeled.to_numpy()[referred_labeled].mean()) if labeled_referred_n else 0.0
    )
    recall = (
        float(y_labeled.to_numpy()[referred_labeled].sum() / y_labeled.sum())
        if y_labeled.sum()
        else 0.0
    )
    base_rate = float(y_labeled.mean())
    report = {
        "policy": name,
        "queue_n": int(len(queue)),
        "queue_referred_n": int(np.asarray(referred).sum()),
        "queue_referral_rate": float(np.asarray(referred).mean()),
        "labeled_n": int(labeled_mask.sum()),
        "labeled_referred_n": labeled_referred_n,
        "precision_at_capacity": precision,
        "recall_at_capacity": recall,
        "lift_at_capacity": float(precision / base_rate) if base_rate else 0.0,
        "base_rate": base_rate,
        "score_ranking": ranking,
        "overall_tpr": _overall_tpr(y_queue, referred),
        "groups": {},
        "fail_rules": {},
    }
    for group_col in AUDIT_GROUPS:
        queue_table = group_referral_table(
            queue[group_col],
            referred,
            y=y_queue,
            scores=scores,
        )
        labeled_table = group_referral_table(
            labeled[group_col],
            referred_labeled,
            y=y_labeled,
            scores=scores_labeled,
        )
        calibration = group_calibration_table(
            labeled[group_col],
            y_labeled,
            scores_labeled,
        )
        fail = evaluate_fail_rule(labeled_table, report["overall_tpr"])
        report["groups"][group_col] = {
            "queue": queue_table,
            "labeled": labeled_table,
            "calibration": calibration,
            "tpr_gap_bootstrap": bootstrap_gap(
                labeled[group_col],
                referred_labeled,
                y_labeled,
            ),
        }
        report["fail_rules"][group_col] = fail
    report["primary_passed"] = all(
        report["fail_rules"][group]["passed"] for group in PRIMARY_AUDIT_GROUPS
    )
    return report


def _missing_loss_run_tpr(policy_report):
    rows = policy_report["groups"]["loss_runs_missing"]["labeled"]
    records = rows.to_dict(orient="records") if hasattr(rows, "to_dict") else rows
    for row in records:
        if str(row["group"]) in {"1", "1.0"}:
            return row.get("tpr")
    return None


def _recommend(policy_reports):
    """Pick a policy after the bakeoff using the pre-registered rule.

    Prefer policies that pass industry and state fail rules. Among those,
    keep policies that also review later claims with missing loss runs.
    Then keep the highest labeled lift. A pass caused only by a lower
    overall TPR is recorded in the reason text.
    """
    passing = [row for row in policy_reports if row["primary_passed"]]
    repaired_missing = [
        row
        for row in passing
        if (_missing_loss_run_tpr(row) or 0) > 0
    ]
    pool = repaired_missing or passing or policy_reports

    def worst_gap(row):
        gaps = [
            row["fail_rules"][group]["max_tpr_gap"]
            for group in PRIMARY_AUDIT_GROUPS
        ]
        gaps = [gap for gap in gaps if gap is not None and gap == gap]
        return max(gaps) if gaps else 1.0

    ranked = sorted(
        pool,
        key=lambda row: (
            0 if row["primary_passed"] else 1,
            -row["lift_at_capacity"],
            worst_gap(row),
        ),
    )
    chosen = ranked[0]
    missing_tpr = _missing_loss_run_tpr(chosen)
    if repaired_missing:
        reason = (
            "Passed the industry and state fail rule, reviewed later claims "
            "with missing loss runs, and kept the highest labeled lift among "
            "those policies."
        )
    elif chosen["primary_passed"]:
        reason = (
            "Passed the industry and state fail rule and kept the highest "
            "labeled lift among passing policies. Missing-loss-run TPR is "
            f"{missing_tpr}."
        )
    else:
        reason = (
            "No policy passed the industry and state fail rule. This is the "
            "remaining policy with the highest labeled lift; deployment stays "
            "conditional."
        )
    return {
        "policy": chosen["policy"],
        "primary_passed": chosen["primary_passed"],
        "lift_at_capacity": chosen["lift_at_capacity"],
        "missing_loss_run_tpr": missing_tpr,
        "reason": reason,
        "passing_policies": [row["policy"] for row in passing],
        "passing_and_missing_reviewed": [row["policy"] for row in repaired_missing],
    }


def run_audit(output_dir=None):
    """Run measurement, baseline audit, what-if probes, and the policy bakeoff."""
    dataset, max_lag = load_audit_dataset()
    train_df, test_df, y_train, y_test = split_labeled(dataset)
    train_df, audit_state = add_audit_columns(train_df)
    test_df, _ = add_audit_columns(test_df, revenue_edges=audit_state["revenue_edges"])
    dataset_audit, _ = add_audit_columns(dataset, revenue_edges=audit_state["revenue_edges"])
    queue = later_queue(dataset_audit)
    queue, _ = add_audit_columns(queue, revenue_edges=audit_state["revenue_edges"])
    labeled_mask = queue["label_available"].to_numpy()

    measurement = {
        "max_reporting_delay_days": max_lag,
        "split_date": str(SPLIT_DATE.date()),
        "rows": int(len(dataset_audit)),
        "labeled_rows": int(dataset_audit["label_available"].sum()),
        "train_labeled_rows": int(len(train_df)),
        "holdout_labeled_rows": int(len(test_df)),
        "later_queue_rows": int(len(queue)),
        "later_unlabeled_rows": int((~queue["label_available"]).sum()),
        "revenue_edges": audit_state["revenue_edges"],
        "slices": {},
        "selection": {},
    }
    for group_col in AUDIT_GROUPS:
        measurement["slices"][group_col] = slice_inventory(dataset_audit, group_col)
        measurement["selection"][group_col] = selection_table(dataset_audit, group_col)

    baseline_search = train_frozen_ranker(train_df, y_train, unaware=False)
    baseline_queue_scores = score_ranker(baseline_search, queue)
    baseline_train_scores = score_ranker(baseline_search, train_df)
    X_train, _ = build_features(train_df)
    proxy = {}
    for group_col in ("industry", "state"):
        proxy[group_col] = {
            "with_group_features": proxy_reconstruction_auc(X_train, train_df[group_col]),
        }

    unaware_search = train_frozen_ranker(train_df, y_train, unaware=True)
    unaware_queue_scores = score_ranker(unaware_search, queue)
    unaware_train_features = transformed_features(unaware_search, train_df, unaware=True)
    for group_col in ("industry", "state"):
        proxy[group_col]["unaware_features"] = proxy_reconstruction_auc(
            unaware_train_features,
            train_df[group_col],
        )

    reweight_search, industry_weights = train_reweighted_ranker(
        train_df, y_train, "industry"
    )
    reweight_queue_scores = score_ranker(reweight_search, queue)

    industry_thresholds = fit_equal_opportunity_thresholds(
        train_df["industry"],
        baseline_train_scores,
        y_train,
    )
    state_thresholds = fit_equal_opportunity_thresholds(
        train_df["state"],
        baseline_train_scores,
        y_train,
    )
    train_claim_rates = (
        train_df.groupby("industry")["target"].mean().astype(float).to_dict()
    )

    policies = []

    baseline_mask = global_referral_mask(baseline_queue_scores)
    policies.append(
        _policy_report(
            "A_unconstrained_ranker",
            queue,
            baseline_queue_scores,
            baseline_mask,
            labeled_mask,
        )
    )

    unaware_mask = global_referral_mask(unaware_queue_scores)
    policies.append(
        _policy_report(
            "B_unaware_ranker",
            queue,
            unaware_queue_scores,
            unaware_mask,
            labeled_mask,
        )
    )

    reweight_mask = global_referral_mask(reweight_queue_scores)
    policies.append(
        _policy_report(
            "C_industry_reweighed_ranker",
            queue,
            reweight_queue_scores,
            reweight_mask,
            labeled_mask,
        )
    )

    industry_threshold_mask = cap_referrals(
        apply_group_thresholds(
            queue["industry"],
            baseline_queue_scores,
            industry_thresholds["thresholds"],
            industry_thresholds["default_threshold"],
        ),
        baseline_queue_scores,
    )
    policies.append(
        _policy_report(
            "D_industry_equal_opportunity_thresholds",
            queue,
            baseline_queue_scores,
            industry_threshold_mask,
            labeled_mask,
        )
    )

    equal_rate_mask = cap_referrals(
        equal_group_rate_mask(queue["industry"], baseline_queue_scores),
        baseline_queue_scores,
    )
    policies.append(
        _policy_report(
            "E_industry_equal_review_share",
            queue,
            baseline_queue_scores,
            equal_rate_mask,
            labeled_mask,
        )
    )

    risk_mask = risk_proportional_mask(
        queue["industry"],
        baseline_queue_scores,
        train_claim_rates,
    )
    policies.append(
        _policy_report(
            "F_industry_risk_proportional_slots",
            queue,
            baseline_queue_scores,
            risk_mask,
            labeled_mask,
        )
    )

    missing_reserve_mask = reserved_group_share_mask(
        queue["loss_runs_missing"],
        baseline_queue_scores,
    )
    policies.append(
        _policy_report(
            "G_missing_loss_run_review_share",
            queue,
            baseline_queue_scores,
            missing_reserve_mask,
            labeled_mask,
        )
    )

    whatif = {
        "capacity_sweep_labeled_holdout": capacity_sweep(
            test_df["target"].astype(int),
            score_ranker(baseline_search, test_df),
        ),
        "missing_loss_runs": missingness_probe(
            test_df,
            score_ranker(baseline_search, test_df),
            test_df["target"].astype(int),
        ),
        "industry_pairs": group_whatif(
            test_df,
            score_ranker(baseline_search, test_df),
            test_df["target"].astype(int),
            "industry",
        ),
        "state_pairs": group_whatif(
            test_df,
            score_ranker(baseline_search, test_df),
            test_df["target"].astype(int),
            "state",
        ),
        "proxy_reconstruction": proxy,
        "industry_thresholds": industry_thresholds,
        "state_thresholds": state_thresholds,
        "baseline_best_params": baseline_search.best_params_,
        "baseline_cv_average_precision": float(baseline_search.best_score_),
        "unaware_cv_average_precision": float(unaware_search.best_score_),
        "reweight_cv_average_precision": float(reweight_search.best_score_),
        "mean_industry_weight": float(np.mean(industry_weights)),
        "baseline_holdout_score_report": score_report(
            "frozen_random_forest",
            y_test,
            score_ranker(baseline_search, test_df),
        ),
    }

    recommendation = _recommend(policies)
    payload = {
        "measurement": measurement,
        "whatif": whatif,
        "policies": policies,
        "recommendation": recommendation,
        "capacity": REFERRAL_CAPACITY,
    }
    output_dir = Path(output_dir or REPORTS_RELATIVE_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)
    serializable = _jsonable(payload)
    (output_dir / "audit.json").write_text(json.dumps(serializable, indent=2))
    return serializable
