import numpy as np

from trafficstream.metrics import mae, mape, report, rmse


def test_basic():
    y = np.array([10.0, 20.0, 30.0])
    p = np.array([12.0, 18.0, 30.0])
    assert mae(y, p) == 4 / 3
    assert np.isclose(rmse(y, p), np.sqrt(8 / 3))
    assert np.isclose(mape(y, p), (0.2 + 0.1 + 0) / 3 * 100)


def test_mask_drops_missing():
    y = np.array([10.0, 0.0, 30.0])
    p = np.array([10.0, 99.0, 33.0])
    assert mae(y, p, mask=y > 0) == 1.5
    assert set(report(y, p, y > 0)) == {"MAE", "RMSE", "MAPE"}


def test_mape_ignores_zero_targets():
    assert np.isclose(mape(np.array([0.0, 10.0]), np.array([5.0, 11.0])), 10.0)
