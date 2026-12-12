"""Simple reference models. All of them take the feature matrix from
features.make_features so they plug into the same evaluation loop."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features import FEATURE_NAMES

_COL = {name: i for i, name in enumerate(FEATURE_NAMES)}


class Persistence:
    """Next value = last value. Hard to beat at 5 minutes."""

    name = "Persistence"

    def fit(self, X, y, mask=None):
        return self

    def predict(self, X):
        return X[:, _COL["flow_lag0"]]


class HistoricalAverage:
    """Mean flow for this sensor at this time of day (weekday/Sat/Sun)."""

    name = "HA"

    def fit(self, X, y, mask=None):
        return self

    def predict(self, X):
        return X[:, _COL["profile_target"]]


class RidgeModel:
    name = "Ridge"

    def __init__(self, alpha: float = 1.0):
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, y, mask=None):
        if mask is not None:
            X, y = X[mask], y[mask]
        with warnings.catch_warnings():
            # lag columns are nearly collinear; ridge copes, scipy still warns
            warnings.simplefilter("ignore")
            self.model.fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.model.predict(X), 0, None)
