"""Train and score the frozen ranking policies used by the fairness audit."""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.config import MODEL_NAME, RANDOM_STATE_SEED, SEARCH_ITERATIONS
from src.evaluate import MODEL_REGISTRY
from src.features import QueueEntryFeatures
from src.fairness.mitigate import kamiran_calders_weights

UNAWARE_DROP_PREFIXES = ("industry_", "state_")
UNAWARE_DROP_COLUMNS = ("industry_claim_rate", "industry_claim_rate_missing")


class DropAuditFeatures(BaseEstimator, TransformerMixin):
    """Drop industry and state signals after queue-entry preprocessing."""

    def fit(self, X, y=None):
        columns = list(pd.DataFrame(X).columns) if not hasattr(X, "columns") else list(X.columns)
        if not columns and hasattr(self, "feature_names_in_"):
            columns = list(self.feature_names_in_)
        self.keep_columns_ = [
            column
            for column in columns
            if column not in UNAWARE_DROP_COLUMNS
            and not str(column).startswith(UNAWARE_DROP_PREFIXES)
        ]
        if not self.keep_columns_:
            raise ValueError("Unaware feature drop removed every column")
        return self

    def transform(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return frame.loc[:, self.keep_columns_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.keep_columns_)


class NamedFrameFeatures(BaseEstimator, TransformerMixin):
    """Fit queue-entry features and keep a DataFrame for later column drops."""

    def fit(self, X, y=None):
        self.inner_ = QueueEntryFeatures()
        self.inner_.fit(X, y)
        return self

    def transform(self, X):
        values = self.inner_.transform(X)
        return pd.DataFrame(values, columns=self.inner_.get_feature_names_out(), index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.inner_.get_feature_names_out()


def _rf_estimator():
    spec = MODEL_REGISTRY[MODEL_NAME]
    return spec["estimator"], spec["param_distributions"]


def train_frozen_ranker(train_df, y_train, sample_weight=None, unaware=False):
    """Tune a random forest on the training period and return the fit search.

    `unaware=True` drops industry, state, and the industry claim-rate
    feature after preprocessing. `sample_weight` is passed to the forest.
    """
    warnings.filterwarnings(
        "ignore",
        message="The total space of parameters",
        category=UserWarning,
    )
    estimator, param_distributions = _rf_estimator()
    steps = [("features", NamedFrameFeatures())]
    if unaware:
        steps.append(("drop_audit", DropAuditFeatures()))
        # Column drop happens on a DataFrame; RandomForest accepts it.
        tuned_params = {
            key.replace("model__", "model__"): value
            for key, value in param_distributions.items()
        }
    else:
        tuned_params = param_distributions
    steps.append(("model", estimator))
    pipeline = Pipeline(steps)
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=tuned_params,
        n_iter=SEARCH_ITERATIONS,
        scoring="average_precision",
        cv=TimeSeriesSplit(n_splits=3),
        random_state=RANDOM_STATE_SEED,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    fit_params = {}
    if sample_weight is not None:
        fit_params["model__sample_weight"] = np.asarray(sample_weight, dtype=float)
    search.fit(train_df, y_train, **fit_params)
    return search


def train_reweighted_ranker(train_df, y_train, group_col):
    """Refit the frozen search setup with Kamiran-Calders weights."""
    weights = kamiran_calders_weights(y_train, train_df[group_col])
    search = train_frozen_ranker(train_df, y_train, sample_weight=weights, unaware=False)
    return search, weights


def score_ranker(search, frame):
    """Return positive-class scores from a fitted search or pipeline."""
    model = search.best_estimator_ if hasattr(search, "best_estimator_") else search
    return model.predict_proba(frame)[:, 1]


def transformed_features(search, frame, unaware=False):
    """Return the numeric matrix seen by the forest, after optional drops."""
    model = search.best_estimator_ if hasattr(search, "best_estimator_") else search
    features = model.named_steps["features"].transform(frame)
    if unaware:
        features = model.named_steps["drop_audit"].transform(features)
    return features
