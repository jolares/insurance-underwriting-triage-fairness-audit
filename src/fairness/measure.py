"""Slice inventory, selection into labels, missingness, and proxy checks."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.config import RANDOM_STATE_SEED

AGE_BINS = [-1, 2, 5, 10, 20, 200]
AGE_LABELS = ["0-2", "3-5", "6-10", "11-20", "21+"]
MISSING_LABEL = "<missing>"


def _group_key(series):
    """Return group labels with missing values kept as their own slice."""
    labels = series.astype("object")
    return labels.where(series.notna(), MISSING_LABEL).astype(str)


def add_audit_columns(df, revenue_edges=None):
    """Add fairness audit slices that are known at queue entry.

    Revenue quartile edges are fit on the provided frame when
    `revenue_edges` is None. Pass training-period edges when scoring later
    rows. Returns `(frame, state)` where `state` stores the edges.
    """
    frame = df.copy()
    frame["loss_runs_missing"] = frame["prior_claim_count_5y"].isna().astype(int)
    frame["revenue_missing"] = frame["annual_revenue"].isna().astype(int)
    frame["age_bin"] = pd.cut(
        frame["years_in_business"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    ).astype("object")
    frame["age_bin"] = frame["age_bin"].where(frame["age_bin"].notna(), MISSING_LABEL)

    observed = frame["annual_revenue"].dropna()
    if revenue_edges is None:
        if observed.empty:
            edges = [0.0, 1.0]
        else:
            _, raw_edges = pd.qcut(observed, q=4, retbins=True, duplicates="drop")
            edges = [float(value) for value in raw_edges]
            edges[0] = min(edges[0], float(observed.min())) - 1e-6
            edges[-1] = max(edges[-1], float(observed.max())) + 1e-6
    else:
        edges = [float(value) for value in revenue_edges]

    quartile = pd.cut(
        frame["annual_revenue"],
        bins=edges,
        include_lowest=True,
        labels=[f"Q{i}" for i in range(1, len(edges))],
    )
    frame["revenue_quartile"] = quartile.astype("object")
    frame.loc[frame["annual_revenue"].isna(), "revenue_quartile"] = MISSING_LABEL
    frame["revenue_quartile"] = frame["revenue_quartile"].fillna(MISSING_LABEL)
    return frame, {"revenue_edges": edges}


def slice_inventory(df, group_col):
    """Return process, label, and missingness rates for each audit slice."""
    groups = _group_key(df[group_col])
    rows = []
    for group, part in df.groupby(groups, dropna=False):
        labeled = part.loc[part["label_available"]] if "label_available" in part else part
        row = {
            "group": group,
            "n": int(len(part)),
            "share": float(len(part) / len(df)) if len(df) else 0.0,
            "bound_rate": float(part["status"].eq("bound").mean()),
            "decline_rate": float(part["status"].eq("declined").mean()),
            "withdraw_rate": float(part["status"].eq("withdrawn").mean()),
            "labeled_rate": (
                float(part["label_available"].mean())
                if "label_available" in part
                else float("nan")
            ),
            "historical_referral_rate": float(part["referred_for_review"].mean()),
            "missing_loss_runs_rate": float(part["prior_claim_count_5y"].isna().mean()),
            "missing_revenue_rate": float(part["annual_revenue"].isna().mean()),
            "claim_rate": (
                float(labeled["target"].astype(float).mean())
                if len(labeled)
                else float("nan")
            ),
            "labeled_n": int(len(labeled)),
        }
        rows.append(row)
    inventory = pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
    return inventory


def selection_table(df, group_col):
    """Compare who receives a mature label inside each audit slice.

    Declined, withdrawn, and immature bound rows stay unlabeled. A low
    labeled share means later fairness metrics speak for a selected subset.
    """
    groups = _group_key(df[group_col])
    rows = []
    for group, part in df.groupby(groups, dropna=False):
        labeled = part["label_available"].astype(bool)
        rows.append(
            {
                "group": group,
                "n": int(len(part)),
                "labeled_n": int(labeled.sum()),
                "unlabeled_n": int((~labeled).sum()),
                "labeled_share": float(labeled.mean()),
                "unlabeled_mean_safety_incidents": float(
                    part.loc[~labeled, "safety_incidents"].mean()
                )
                if (~labeled).any()
                else float("nan"),
                "labeled_mean_safety_incidents": float(
                    part.loc[labeled, "safety_incidents"].mean()
                )
                if labeled.any()
                else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def proxy_reconstruction_auc(features, group_labels, seed=RANDOM_STATE_SEED):
    """Score how well remaining features reconstruct an audit group.

    Uses out-of-fold random-forest probabilities. Binary groups use ROC
    AUC. Multi-class groups use macro one-vs-one AUC. Returns a dict with
    `auc` set to None when a class is too small to score.
    """
    labels = pd.Series(group_labels).astype(str)
    mask = labels.ne(MISSING_LABEL) & labels.ne("nan")
    X = np.asarray(features)[mask.to_numpy()]
    y = labels.loc[mask]
    class_counts = y.value_counts()
    result = {
        "n": int(len(y)),
        "n_classes": int(y.nunique()),
        "auc": None,
        "reason": None,
    }
    if y.nunique() < 2:
        result["reason"] = "fewer than two classes"
        return result
    if int(class_counts.min()) < 5:
        result["reason"] = "a class has fewer than 5 rows"
        return result

    model = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=4,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced",
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    proba = cross_val_predict(model, X, y, cv=folds, method="predict_proba")
    if y.nunique() == 2:
        positive = sorted(y.unique())[1]
        auc = roc_auc_score((y == positive).astype(int), proba[:, 1])
    else:
        auc = roc_auc_score(y, proba, multi_class="ovo", average="macro")
    result["auc"] = float(auc)
    return result
