import numpy as np
import pytest

from trafficstream.data import synthetic
from trafficstream.features import LAGS, Profile, make_features, targets
from trafficstream.models import GBMForecaster

HORIZONS = (1, 3)


@pytest.fixture(scope="session")
def data():
    return synthetic(num_steps=288 * 21, num_nodes=10, seed=1)


@pytest.fixture(scope="session")
def profile(data):
    a, b = data.splits["train"]
    return Profile(data.timestamps[0].dayofweek).fit(data.flow[a:b], data.missing[a:b])


@pytest.fixture(scope="session")
def trained(data, profile):
    """Tiny LightGBM per horizon, saved to text so each test gets a fresh copy."""
    a, b = data.splits["train"]
    texts = {}
    for h in HORIZONS:
        t = np.arange(LAGS - 1, b - h)
        X = make_features(data.values, t, t, h, profile, data.adj_in, data.adj_out)
        y, m = targets(data.flow, data.missing, t, h)
        g = GBMForecaster({"num_leaves": 15, "min_data_in_leaf": 20}, num_rounds=60).fit(X, y, m)
        texts[h] = g.booster.model_to_string()
    return texts


@pytest.fixture
def models(trained):
    import lightgbm as lgb

    out = {}
    for h, txt in trained.items():
        g = GBMForecaster()
        g.booster = lgb.Booster(model_str=txt)
        out[h] = g
    return out
