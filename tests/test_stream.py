import numpy as np

from trafficstream.data import FLOW, STEPS_PER_DAY
from trafficstream.features import make_features, targets
from trafficstream.metrics import mae
from trafficstream.stream import InMemoryBroker, StreamProcessor, replay
from trafficstream.stream.processor import TOPIC_PREDICTIONS
from trafficstream.stream.replay import TOPIC_READINGS


def _run(data, raw, profile, models, start, end, **kw):
    broker = InMemoryBroker()
    proc = StreamProcessor(models, profile, data.adj_in, data.adj_out, broker=broker, **kw)
    for _ in replay(raw, data.timestamps, broker, start, end):
        for msg in broker.poll(TOPIC_READINGS):
            proc.process(msg)
    return proc, broker


def _raw(data):
    raw = data.values.copy()
    raw[data.missing, FLOW] = 0
    return raw


def test_broker_fifo():
    b = InMemoryBroker()
    for i in range(5):
        b.publish("t", {"i": i})
    assert [m["i"] for m in b.poll("t", 3)] == [0, 1, 2]
    assert b.pending("t") == 2


def test_static_stream_equals_offline(data, profile, models):
    """Prequential MAE of the static stream = batch MAE on the same origins."""
    start, end = data.splits["test"]
    proc, broker = _run(data, _raw(data), profile, models, start - 20, end)
    hist = proc.history_frame()
    h = 3
    g = hist[(hist.horizon == h) & (hist.step >= start + 20)]
    stream_mae = g.abs_err_sum.sum() / g.n.sum()

    origins = g.step.to_numpy() - h
    X = make_features(data.values, origins, origins, h, profile, data.adj_in, data.adj_out)
    y, m = targets(data.flow, data.missing, origins, h)
    assert np.isclose(stream_mae, mae(y, models[h].predict(X), m), rtol=1e-5)
    assert broker.pending(TOPIC_PREDICTIONS) > 0


def test_bias_mode_recovers_from_level_shift(data, profile, models):
    start, end = data.splits["test"]
    raw = _raw(data)
    onset = start + STEPS_PER_DAY
    raw[onset:, :, FLOW] *= 1.3
    static, _ = _run(data, raw, profile, models, start, end)
    adaptive, _ = _run(data, raw, profile, models, start, end, mode="bias", ewm_alpha=0.05)

    def after(p):
        g = p.history_frame()
        g = g[(g.horizon == 1) & (g.step >= onset + 288)]
        return g.abs_err_sum.sum() / g.n.sum()

    assert after(adaptive) < 0.8 * after(static)


def test_handles_gap_in_feed(data, profile, models):
    raw = _raw(data)
    proc = StreamProcessor(models, profile, data.adj_in, data.adj_out)
    from trafficstream.stream.replay import tick_message

    for s in list(range(0, 30)) + list(range(35, 60)):     # five ticks never arrive
        proc.process(tick_message(s, data.timestamps[s], raw[s]))
    assert proc.step == 59 and proc.seen == 60


def test_refit_fires_on_drift_and_not_before(data, profile, models):
    """With an error profile and a low threshold, a big level shift triggers
    a refit; the quiet first days do not."""
    start, end = data.splits["test"]
    raw = _raw(data)
    onset = start + STEPS_PER_DAY
    raw[onset:, :, FLOW] *= 1.5
    err_prof = {h: np.full(STEPS_PER_DAY, 8.0) for h in models}
    proc, _ = _run(data, raw, profile, models, start - 2 * STEPS_PER_DAY, end, mode="refit",
                   error_profile=err_prof, refit_rounds=5,
                   drift_cfg={"delta": 0.05, "threshold": 20.0, "burn_in": 50, "min_gap_steps": 288})
    assert proc.events, "expected at least one refit"
    assert all(e["step"] >= onset for e in proc.events)
    assert proc.models[1].booster.num_trees() > 60
