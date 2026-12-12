import numpy as np

from trafficstream.stream import PageHinkley


def test_quiet_on_stationary_noise():
    rng = np.random.default_rng(0)
    ph = PageHinkley(delta=0.05, threshold=8.0, burn_in=100)
    assert not any(ph.update(x) for x in rng.normal(1.0, 0.15, 3000))


def test_fires_after_upward_shift():
    rng = np.random.default_rng(1)
    ph = PageHinkley(delta=0.05, threshold=8.0, burn_in=100)
    for x in rng.normal(1.0, 0.15, 500):
        assert not ph.update(x)
    fired_at = None
    for i, x in enumerate(rng.normal(1.4, 0.15, 500)):
        if ph.update(x):
            fired_at = i
            break
    assert fired_at is not None and fired_at < 60


def test_reset():
    ph = PageHinkley(burn_in=1)
    for _ in range(50):
        ph.update(5.0)
    ph.reset()
    assert ph.n == 0 and ph.statistic == 0
