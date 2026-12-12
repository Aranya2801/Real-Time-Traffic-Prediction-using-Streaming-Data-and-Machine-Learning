"""LightGBM, one model per horizon (direct multi-step strategy).

Separate models per horizon cost more to train but avoid feeding predictions
back in as inputs, which compounds errors at 30-60 minutes.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from ..features import FEATURE_NAMES

DEFAULT_PARAMS = dict(
    objective="l1",
    learning_rate=0.1,
    num_leaves=63,
    min_data_in_leaf=200,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
    num_threads=2,
    seed=7,
)


class GBMForecaster:
    name = "LightGBM"

    def __init__(self, params: dict | None = None, num_rounds: int = 1200, early_stop: int = 50):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.num_rounds = num_rounds
        self.early_stop = early_stop
        self.booster: lgb.Booster | None = None

    def fit(self, X, y, mask=None, X_val=None, y_val=None, mask_val=None):
        if mask is not None:
            X, y = X[mask], y[mask]
        names = FEATURE_NAMES if X.shape[1] == len(FEATURE_NAMES) else "auto"   # ablations pass subsets
        dtrain = lgb.Dataset(X, y, feature_name=names, free_raw_data=False)
        valid, callbacks = [], []
        if X_val is not None:
            if mask_val is not None:
                X_val, y_val = X_val[mask_val], y_val[mask_val]
            valid = [lgb.Dataset(X_val, y_val, reference=dtrain)]
            callbacks = [lgb.early_stopping(self.early_stop, verbose=False)]
        self.booster = lgb.train(self.params, dtrain, self.num_rounds, valid_sets=valid, callbacks=callbacks)
        return self

    def update(self, X, y, mask=None, extra_rounds: int = 40):
        """Continue boosting on recent data. Used by the adaptive stream mode."""
        if mask is not None:
            X, y = X[mask], y[mask]
        self.booster = lgb.train(
            self.params, lgb.Dataset(X, y, feature_name=FEATURE_NAMES), extra_rounds,
            init_model=self.booster, keep_training_booster=True,
        )
        return self

    def predict(self, X):
        # one thread is faster for the 170-row batches the stream sends
        threads = 1 if len(X) < 5000 else 0
        return np.clip(self.booster.predict(X, num_threads=threads), 0, None)

    def save(self, path):
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path):
        m = cls()
        m.booster = lgb.Booster(model_file=str(path))
        return m
