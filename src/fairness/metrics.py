"""Ranking-under-capacity fairness metrics and the pre-registered fail rule."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.config import (
    BOOTSTRAP_SAMPLES,
    MIN_SLICE_N,
    MIN_SLICE_POSITIVES,
    RANDOM_STATE_SEED,
    REFERRAL_CAPACITY,
    TPR_GAP_FAIL,
)
from src.fairness.measure import MISSING_LABEL, _group_key


def referral_count(n, capacity=REFERRAL_CAPACITY):
    """Return the integer referral budget for `n` rows."""
    if n <= 0:
        return 0
    return max(1, int(round(capacity * n)))


def global_referral_mask(scores, capacity=REFERRAL_CAPACITY):
    """Select the top-scoring share of rows at the planned capacity."""
    scores = np.asarray(scores, dtype=float)
    k = referral_count(len(scores), capacity)
    mask = np.zeros(len(scores), dtype=bool)
    if k == 0:
        return mask
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    mask[top_idx] = True
    return mask


def group_referral_table(
    groups,
    referred,
    y=None,
    scores=None,
    min_n=MIN_SLICE_N,
):
    """Summarize referral rates, and error rates when labels exist.

    `y` may contain missing values. TPR and precision use labeled rows
    only. Every group is kept; `meets_min_n` marks slices large enough
    for the fail rule.
    """
    groups = _group_key(pd.Series(groups))
    referred = np.asarray(referred).astype(bool)
    frame = pd.DataFrame({"group": groups.to_numpy(), "referred": referred})
    if y is not None:
        frame["y"] = pd.Series(y).to_numpy()
        frame["labeled"] = pd.Series(y).notna().to_numpy()
    if scores is not None:
        frame["score"] = np.asarray(scores, dtype=float)

    rows = []
    for group, part in frame.groupby("group", dropna=False):
        row = {
            "group": group,
            "n": int(len(part)),
            "referred_n": int(part["referred"].sum()),
            "referral_rate": float(part["referred"].mean()),
            "meets_min_n": bool(len(part) >= min_n),
        }
        if scores is not None:
            row["mean_score"] = float(part["score"].mean())
        if y is not None:
            labeled = part.loc[part["labeled"]]
            positives = labeled.loc[labeled["y"].astype(float) > 0]
            referred_labeled = labeled.loc[labeled["referred"]]
            row["labeled_n"] = int(len(labeled))
            row["positives"] = int(len(positives))
            row["claim_rate"] = (
                float(labeled["y"].astype(float).mean()) if len(labeled) else float("nan")
            )
            row["tpr"] = (
                float(positives["referred"].mean()) if len(positives) else float("nan")
            )
            row["precision"] = (
                float(referred_labeled["y"].astype(float).mean())
                if len(referred_labeled)
                else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def adverse_impact_ratio(referral_rates):
    """Return min/max referral rate. Values near 1 mean similar review rates."""
    rates = pd.Series(referral_rates, dtype=float).dropna()
    if rates.empty or float(rates.max()) == 0.0:
        return float("nan")
    return float(rates.min() / rates.max())


def tpr_gap(tpr_values):
    """Return max minus min TPR across groups with observed positives."""
    values = pd.Series(tpr_values, dtype=float).dropna()
    if values.empty:
        return float("nan")
    return float(values.max() - values.min())


def expected_calibration_error(y, scores, n_bins=8):
    """Return quantile-binned expected calibration error on labeled rows."""
    y = np.asarray(y, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0:
        return float("nan")
    unique = np.unique(scores)
    bins = min(n_bins, max(1, len(unique)))
    try:
        quantiles = pd.qcut(scores, q=bins, duplicates="drop")
    except ValueError:
        return float(abs(scores.mean() - y.mean()))
    total = 0.0
    weight = 0
    for _, idx in pd.Series(np.arange(len(y))).groupby(quantiles, observed=False):
        if len(idx) == 0:
            continue
        total += abs(scores[idx].mean() - y[idx].mean()) * len(idx)
        weight += len(idx)
    return float(total / weight) if weight else float("nan")


def group_calibration_table(groups, y, scores, min_n=MIN_SLICE_N):
    """Compare mean score with observed claim rate inside each group."""
    groups = _group_key(pd.Series(groups))
    frame = pd.DataFrame(
        {
            "group": groups.to_numpy(),
            "y": np.asarray(y, dtype=float),
            "score": np.asarray(scores, dtype=float),
        }
    )
    rows = []
    for group, part in frame.groupby("group", dropna=False):
        rows.append(
            {
                "group": group,
                "n": int(len(part)),
                "mean_score": float(part["score"].mean()),
                "claim_rate": float(part["y"].mean()),
                "calibration_gap": float(part["score"].mean() - part["y"].mean()),
                "ece": expected_calibration_error(part["y"], part["score"]),
                "meets_min_n": bool(len(part) >= min_n),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def bootstrap_gap(
    groups,
    referred,
    y,
    n_boot=BOOTSTRAP_SAMPLES,
    seed=RANDOM_STATE_SEED,
):
    """Bootstrap the TPR gap on labeled holdout rows.

    Returns the point gap plus a percentile 95% interval.
    """
    groups = np.asarray(_group_key(pd.Series(groups)))
    referred = np.asarray(referred).astype(bool)
    y = np.asarray(y, dtype=float)
    labeled = ~np.isnan(y)
    groups, referred, y = groups[labeled], referred[labeled], y[labeled]
    point = tpr_gap(group_referral_table(groups, referred, y=y, min_n=1)["tpr"])
    rng = np.random.default_rng(seed)
    gaps = []
    n = len(y)
    if n == 0:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        table = group_referral_table(groups[idx], referred[idx], y=y[idx], min_n=1)
        gaps.append(tpr_gap(table["tpr"]))
    gaps = np.asarray(gaps, dtype=float)
    return {
        "point": float(point) if point == point else float("nan"),
        "ci_low": float(np.nanpercentile(gaps, 2.5)),
        "ci_high": float(np.nanpercentile(gaps, 97.5)),
        "n_boot": int(n_boot),
    }


def evaluate_fail_rule(
    group_table,
    overall_tpr,
    tpr_gap_fail=TPR_GAP_FAIL,
    min_n=MIN_SLICE_N,
    min_positives=MIN_SLICE_POSITIVES,
):
    """Apply the pre-registered equal-opportunity fail rule.

    A group fails when it is large enough, has enough positives, and its
    TPR is more than `tpr_gap_fail` below the overall TPR.
    """
    details = []
    failed = []
    eligible = group_table.loc[
        group_table["n"].ge(min_n) & group_table["positives"].ge(min_positives)
    ]
    for row in eligible.itertuples(index=False):
        shortfall = float(overall_tpr - row.tpr) if row.tpr == row.tpr else float("nan")
        failed_group = bool(shortfall == shortfall and shortfall > tpr_gap_fail)
        details.append(
            {
                "group": row.group,
                "n": int(row.n),
                "positives": int(row.positives),
                "tpr": float(row.tpr) if row.tpr == row.tpr else None,
                "tpr_shortfall": shortfall if shortfall == shortfall else None,
                "failed": failed_group,
            }
        )
        if failed_group:
            failed.append(row.group)
    rates = group_table.loc[group_table["n"].ge(min_n), "referral_rate"]
    tprs = eligible["tpr"] if len(eligible) else pd.Series(dtype=float)
    return {
        "passed": len(failed) == 0,
        "failed_groups": failed,
        "max_tpr_gap": tpr_gap(tprs),
        "referral_air": adverse_impact_ratio(rates),
        "overall_tpr": float(overall_tpr) if overall_tpr == overall_tpr else None,
        "details": details,
    }


def similar_risk_pair_gap(frame, score_col, group_col, referred_col, risk_cols):
    """Compare referral decisions for nearest neighbors in different groups.

    Neighbors are matched on z-scored `risk_cols`. The pair gap is the
    share of rows whose referral flag differs from that neighbor.
    """
    work = frame.dropna(subset=list(risk_cols) + [score_col, group_col]).copy()
    if len(work) < 2:
        return {
            "n_pairs": 0,
            "referral_disagreement_rate": float("nan"),
            "mean_abs_score_diff": float("nan"),
        }
    scaler = StandardScaler()
    risk = scaler.fit_transform(work[list(risk_cols)].to_numpy(dtype=float))
    groups = _group_key(work[group_col]).to_numpy()
    referred = work[referred_col].to_numpy().astype(bool)
    scores = work[score_col].to_numpy(dtype=float)
    nn = NearestNeighbors(n_neighbors=min(25, len(work)))
    nn.fit(risk)
    _, indices = nn.kneighbors(risk)
    disagreements = []
    score_diffs = []
    for i, neighbors in enumerate(indices):
        match = None
        for j in neighbors:
            if j != i and groups[j] != groups[i]:
                match = j
                break
        if match is None:
            continue
        disagreements.append(bool(referred[i] != referred[match]))
        score_diffs.append(abs(scores[i] - scores[match]))
    if not disagreements:
        return {
            "n_pairs": 0,
            "referral_disagreement_rate": float("nan"),
            "mean_abs_score_diff": float("nan"),
        }
    return {
        "n_pairs": int(len(disagreements)),
        "referral_disagreement_rate": float(np.mean(disagreements)),
        "mean_abs_score_diff": float(np.mean(score_diffs)),
    }
