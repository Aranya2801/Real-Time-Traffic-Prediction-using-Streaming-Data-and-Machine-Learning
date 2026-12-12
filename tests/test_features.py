import numpy as np

from trafficstream.data import FLOW, forward_fill
from trafficstream.features import FEATURE_NAMES, LAGS, make_features
from trafficstream.stream import InMemoryBroker, StreamProcessor, replay
from trafficstream.stream.replay import TOPIC_READINGS


def test_shape_and_names(data, profile):
    t = np.arange(LAGS - 1, LAGS + 9)
    X = make_features(data.values, t, t, 3, profile, data.adj_in, data.adj_out)
    assert X.shape == (10 * data.num_nodes, len(FEATURE_NAMES))
    assert np.isfinite(X).all()


def test_lag_columns_are_past_values(data, profile):
    t = np.array([100])
    X = make_features(data.values, t, t, 1, profile, data.adj_in, data.adj_out)
    for k in range(LAGS):
        np.testing.assert_allclose(X[:, k], data.values[100 - k, :, FLOW])


def test_no_future_leakage(data, profile):
    """Changing anything after the origin must not change the features."""
    t = np.array([500])
    X1 = make_features(data.values, t, t, 12, profile, data.adj_in, data.adj_out)
    v = data.values.copy()
    v[501:] = 0
    X2 = make_features(v, t, t, 12, profile, data.adj_in, data.adj_out)
    np.testing.assert_array_equal(X1, X2)


def test_forward_fill():
    x = np.array([[5.0], [0.0], [0.0], [7.0]])
    miss = x == 0
    np.testing.assert_array_equal(forward_fill(x, miss)[:, 0], [5, 5, 5, 7])


def test_stream_features_match_offline(data, profile, models):
    """The processor's ring-buffer features must equal the batch features."""
    raw = data.values.copy()
    raw[data.missing, FLOW] = 0
    broker = InMemoryBroker()
    proc = StreamProcessor(models, profile, data.adj_in, data.adj_out, broker=broker)
    start, end = 0, 400
    checked = 0
    for step in replay(raw, data.timestamps, broker, start, end):
        for msg in broker.poll(TOPIC_READINGS):
            proc.process(msg)
        if step >= 50 and step % 7 == 0:
            for h in models:
                X_stream = proc.pending[h][step + h][2]
                X_batch = make_features(data.values, np.array([step]), np.array([step]), h,
                                        profile, data.adj_in, data.adj_out)
                np.testing.assert_allclose(X_stream, X_batch, rtol=1e-6, atol=1e-5)
                checked += 1
    assert checked > 50
