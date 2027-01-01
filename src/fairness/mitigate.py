"""Mitigations that keep a global referral capacity."""

import numpy as np
import pandas as pd

from src.config import REFERRAL_CAPACITY
from src.fairness.measure import MISSING_LABEL, _group_key
from src.fairness.metrics import global_referral_mask, referral_count


def kamiran_calders_weights(y, groups):
    """Return mean-one reweighing weights from Kamiran and Calders (2012).

    Each row is weighted by P(Y) P(A) / P(Y, A) so the protected or audit
    group and the label are independent in the weighted training table.
    Empty cells receive weight 1.
    """
    y = pd.Series(y).astype(int).reset_index(drop=True)
    groups = _group_key(pd.Series(groups)).reset_index(drop=True)
    n = len(y)
    weights = np.ones(n, dtype=float)
    if n == 0:
        return weights
    p_y = y.value_counts(normalize=True)
    p_a = groups.value_counts(normalize=True)
    joint = pd.crosstab(y, groups, normalize=True)
    for i in range(n):
        yi = int(y.iloc[i])
        ai = groups.iloc[i]
        denom = float(joint.loc[yi, ai]) if yi in joint.index and ai in joint.columns else 0.0
        if denom <= 0:
            weights[i] = 1.0
        else:
            weights[i] = float(p_y.loc[yi] * p_a.loc[ai] / denom)
    mean = float(weights.mean())
    if mean > 0:
        weights = weights / mean
    return weights


def _take_top(scores, k):
    """Return a boolean mask for the top `k` scores."""
    mask = np.zeros(len(scores), dtype=bool)
    if k <= 0 or len(scores) == 0:
        return mask
    k = min(k, len(scores))
    top_idx = np.argsort(-np.asarray(scores, dtype=float), kind="mergesort")[:k]
    mask[top_idx] = True
    return mask


def equal_group_rate_mask(groups, scores, capacity=REFERRAL_CAPACITY):
    """Refer the same share of each group, then leave the budget unscaled.

    Each group contributes `round(capacity * n_g)` referrals. The global
    count can differ slightly from the planned capacity because of rounding.
    """
    groups = _group_key(pd.Series(groups)).to_numpy()
    scores = np.asarray(scores, dtype=float)
    mask = np.zeros(len(scores), dtype=bool)
    for group in pd.unique(groups):
        idx = np.flatnonzero(groups == group)
        k_g = int(round(capacity * len(idx)))
        local = _take_top(scores[idx], k_g)
        mask[idx] = local
    if not mask.any():
        return global_referral_mask(scores, capacity)
    return mask


def fit_equal_opportunity_thresholds(groups, scores, y, capacity=REFERRAL_CAPACITY):
    """Fit per-group score thresholds on labeled training rows.

    Thresholds are chosen so TPR among later claims is similar across
    groups, then the candidate whose training referral rate is closest to
    capacity is kept. Serving uses scores and groups only.
    """
    groups = _group_key(pd.Series(groups)).reset_index(drop=True)
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=float)
    labeled = ~np.isnan(y)
    k = referral_count(int(labeled.sum()) or len(scores), capacity)
    labeled_scores = scores[labeled] if labeled.any() else scores
    if len(labeled_scores) == 0:
        return {
            "thresholds": {},
            "default_threshold": 1.0,
            "target_tpr": None,
            "train_referral_rate": 0.0,
            "train_tpr_gap": float("nan"),
        }
    order = np.argsort(-labeled_scores, kind="mergesort")
    default_threshold = float(labeled_scores[order[min(k, len(order)) - 1]])

    best = None
    for target in np.arange(0.20, 0.96, 0.05):
        thresholds = {}
        tprs = []
        referred = np.zeros(len(scores), dtype=bool)
        for group in pd.unique(groups):
            idx = np.flatnonzero(groups.to_numpy() == group)
            group_scores = scores[idx]
            group_y = y[idx]
            positives = group_y == 1
            if positives.sum() == 0:
                threshold = default_threshold
            else:
                pos_scores = np.sort(group_scores[positives])[::-1]
                need = max(1, int(np.ceil(target * len(pos_scores))))
                need = min(need, len(pos_scores))
                threshold = float(pos_scores[need - 1])
            thresholds[str(group)] = threshold
            group_referred = group_scores >= threshold
            referred[idx] = group_referred
            if positives.sum():
                tprs.append(float(group_referred[positives].mean()))
        train_referral_rate = float(referred[labeled].mean()) if labeled.any() else float(referred.mean())
        gap = float(max(tprs) - min(tprs)) if tprs else float("nan")
        candidate = {
            "thresholds": thresholds,
            "default_threshold": default_threshold,
            "target_tpr": float(target),
            "train_referral_rate": train_referral_rate,
            "train_tpr_gap": gap,
        }
        if best is None:
            best = candidate
            continue
        better_capacity = abs(train_referral_rate - capacity) < abs(
            best["train_referral_rate"] - capacity
        )
        same_capacity = np.isclose(
            abs(train_referral_rate - capacity),
            abs(best["train_referral_rate"] - capacity),
        )
        better_gap = (gap == gap) and (
            best["train_tpr_gap"] != best["train_tpr_gap"] or gap < best["train_tpr_gap"]
        )
        if better_capacity or (same_capacity and better_gap):
            best = candidate
    return best


def apply_group_thresholds(groups, scores, thresholds, default_threshold):
    """Refer a row when its score meets the threshold for its group."""
    groups = _group_key(pd.Series(groups)).to_numpy()
    scores = np.asarray(scores, dtype=float)
    mask = np.zeros(len(scores), dtype=bool)
    for i, group in enumerate(groups):
        threshold = thresholds.get(str(group), default_threshold)
        mask[i] = scores[i] >= threshold
    return mask


def cap_referrals(mask, scores, capacity=REFERRAL_CAPACITY):
    """Force a referral mask back onto the planned global capacity."""
    scores = np.asarray(scores, dtype=float)
    mask = np.asarray(mask).astype(bool)
    k = referral_count(len(scores), capacity)
    selected = np.flatnonzero(mask)
    if len(selected) > k:
        keep = selected[np.argsort(-scores[selected], kind="mergesort")[:k]]
        out = np.zeros(len(scores), dtype=bool)
        out[keep] = True
        return out
    if len(selected) < k:
        remaining = np.flatnonzero(~mask)
        need = k - len(selected)
        add = remaining[np.argsort(-scores[remaining], kind="mergesort")[:need]]
        out = mask.copy()
        out[add] = True
        return out
    return mask


def reserved_group_share_mask(flag, scores, capacity=REFERRAL_CAPACITY):
    """Give a flagged slice its population share of the review budget.

    Flagged rows receive `round(capacity * n_flagged)` slots, filled by
    score. Remaining slots go to the highest-scoring unflagged rows. The
    global referral count stays at the planned capacity.
    """
    flag = np.asarray(flag).astype(bool)
    scores = np.asarray(scores, dtype=float)
    k = referral_count(len(scores), capacity)
    reserved = int(round(capacity * int(flag.sum())))
    reserved = min(reserved, int(flag.sum()), k)
    mask = np.zeros(len(scores), dtype=bool)
    if reserved:
        flagged_idx = np.flatnonzero(flag)
        chosen = flagged_idx[np.argsort(-scores[flagged_idx], kind="mergesort")[:reserved]]
        mask[chosen] = True
    return cap_referrals(mask, scores, capacity)


def risk_proportional_mask(groups, scores, claim_rates, capacity=REFERRAL_CAPACITY):
    """Allocate review slots in proportion to group size times train claim rate."""
    groups = _group_key(pd.Series(groups)).to_numpy()
    scores = np.asarray(scores, dtype=float)
    k = referral_count(len(scores), capacity)
    overall = float(np.nanmean(list(claim_rates.values()))) if claim_rates else 0.0
    raw = {}
    for group in pd.unique(groups):
        n_g = int((groups == group).sum())
        rate = float(claim_rates.get(group, claim_rates.get(str(group), overall)))
        raw[group] = n_g * max(rate, 0.0)
    total = sum(raw.values()) or 1.0
    slots = {group: int(np.floor(k * value / total)) for group, value in raw.items()}
    remainders = sorted(
        raw.keys(),
        key=lambda group: (k * raw[group] / total) - slots[group],
        reverse=True,
    )
    leftover = k - sum(slots.values())
    for group in remainders:
        if leftover <= 0:
            break
        slots[group] += 1
        leftover -= 1
    mask = np.zeros(len(scores), dtype=bool)
    for group, k_g in slots.items():
        idx = np.flatnonzero(groups == group)
        mask[idx] = _take_top(scores[idx], min(k_g, len(idx)))
    return cap_referrals(mask, scores, capacity)
