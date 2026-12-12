"""Replays a dataset slice as a stream of 5-minute ticks.

One message per tick carries every sensor's reading, which is how the PeMS
clearinghouse exports arrive. Raw values are sent, zeros included: cleaning
is the processor's job, as it would be with a live feed.
"""
from __future__ import annotations

import time

import numpy as np

TOPIC_READINGS = "traffic.readings"


def tick_message(step: int, ts, raw: np.ndarray) -> dict:
    return {
        "step": int(step),
        "ts": str(ts),
        # no rounding here: it made streamed features differ from the
        # training features (caught by test_stream_features_match_offline)
        "flow": raw[:, 0].tolist(),
        "occ": raw[:, 1].tolist(),
        "speed": raw[:, 2].tolist(),
    }


def replay(raw: np.ndarray, timestamps, broker, start: int, end: int, speedup: float | None = None,
           topic: str = TOPIC_READINGS):
    """Publish ticks start..end-1. speedup=None sends as fast as possible;
    speedup=300 sends one tick per second."""
    for step in range(start, end):
        broker.publish(topic, tick_message(step, timestamps[step], raw[step]))
        if speedup:
            time.sleep(300.0 / speedup)
        yield step
