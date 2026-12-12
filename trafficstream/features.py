"""Feature construction shared by offline training and the streaming processor.

`make_features` only ever looks at the last LAGS readings before the forecast
origin, so the stream processor can call it on its 12-step ring buffer and get
exactly the same rows the model was trained on. tests/test_features.py checks
this on every commit, because train/serve skew was the first bug I hit when
wiring up the stream.
"""
from __future__ import annotations

import numpy as np

from .data import FLOW, OCC, SPEED, STEPS_PER_DAY

LAGS = 12  # one hour of history

FEATURE_NAMES = (
    [f"flow_lag{k}" for k in range(LAGS)]
    + [f"speed_lag{k}" for k in range(3)]
    + [f"occ_lag{k}" for k in range(3)]
    + ["flow_mean1h", "flow_std1h", "flow_diff1"]
    + ["up_flow_lag0", "up_flow_lag1", "down_flow_lag0", "down_flow_lag1", "up_speed_lag0", "down_speed_lag0"]
    + ["tod_sin", "tod_cos", "dow", "weekend"]
    + ["profile_target", "profile_now", "dev_from_profile"]
)


def day_type(step: np.ndarray, start_dow: int) -> np.ndarray:
    """0 = weekday, 1 = Saturday, 2 = Sunday."""
    dow = (start_dow + step // STEPS_PER_DAY) % 7
    return np.where(dow == 5, 1, np.where(dow == 6, 2, 0))


class Profile:
    """Historical average flow per sensor, by day type and 5-minute slot.

    This is also the 'HA' baseline. Fitted on the training range only.
    """

    def __init__(self, start_dow: int):
        self.start_dow = start_dow
        self.table = None  # (3, 288, N)

    def fit(self, flow: np.ndarray, missing: np.ndarray, step0: int = 0) -> "Profile":
        T, N = flow.shape
        steps = step0 + np.arange(T)
        dt = day_type(steps, self.start_dow)
        slot = steps % STEPS_PER_DAY
        sums = np.zeros((3, STEPS_PER_DAY, N))
        counts = np.zeros((3, STEPS_PER_DAY, N))
        ok = (~missing).astype(float)
        np.add.at(sums, (dt, slot), flow * ok)
        np.add.at(counts, (dt, slot), ok)
        table = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
        # holes (rare): fall back to the weekday curve, then to the sensor mean
        table = np.where(np.isnan(table), table[0:1], table)
        sensor_mean = np.nanmean(np.where(missing, np.nan, flow), axis=0)
        table = np.where(np.isnan(table), sensor_mean[None, None, :], table)
        self.table = table.astype(np.float32)
        return self

    def lookup(self, steps: np.ndarray) -> np.ndarray:
        """steps: (n,) absolute step indices -> (n, N)."""
        steps = np.asarray(steps)
        return self.table[day_type(steps, self.start_dow), steps % STEPS_PER_DAY]


def make_features(
    values: np.ndarray,
    t_idx: np.ndarray,
    abs_steps: np.ndarray,
    horizon: int,
    profile: Profile,
    adj_in: np.ndarray,
    adj_out: np.ndarray,
) -> np.ndarray:
    """Build the design matrix for forecast origins t_idx.

    values    : (L, N, 3) readings, already gap-filled
    t_idx     : (n,) positions inside `values` used as forecast origin (>= LAGS-1)
    abs_steps : (n,) absolute step number of each origin (for calendar features)
    horizon   : steps ahead (1 = 5 min)

    Returns (n * N, F) with rows ordered origin-major, sensor-minor.
    """
    t_idx = np.asarray(t_idx)
    abs_steps = np.asarray(abs_steps)
    n, N = len(t_idx), values.shape[1]
    lag_idx = t_idx[:, None] - np.arange(LAGS)[None, :]          # (n, LAGS)
    flow = values[lag_idx, :, FLOW]                                # (n, LAGS, N)
    speed = values[lag_idx[:, :3], :, SPEED]
    occ = values[lag_idx[:, :3], :, OCC]

    has_up = adj_in.sum(1) > 0
    has_down = adj_out.sum(1) > 0
    up_flow = np.where(has_up, flow[:, :2] @ adj_in.T, flow[:, :2])     # (n, 2, N)
    down_flow = np.where(has_down, flow[:, :2] @ adj_out.T, flow[:, :2])
    up_speed = np.where(has_up, speed[:, 0] @ adj_in.T, speed[:, 0])    # (n, N)
    down_speed = np.where(has_down, speed[:, 0] @ adj_out.T, speed[:, 0])

    target_steps = abs_steps + horizon
    tod = (target_steps % STEPS_PER_DAY) / STEPS_PER_DAY
    dow = (profile.start_dow + target_steps // STEPS_PER_DAY) % 7
    prof_target = profile.lookup(target_steps)                      # (n, N)
    prof_now = profile.lookup(abs_steps)

    def per_origin(v):  # (n,) -> (n, N)
        return np.broadcast_to(np.asarray(v, dtype=np.float32)[:, None], (n, N))

    cols = (
        [flow[:, k] for k in range(LAGS)]
        + [speed[:, k] for k in range(3)]
        + [occ[:, k] for k in range(3)]
        + [flow.mean(1), flow.std(1), flow[:, 0] - flow[:, 1]]
        + [up_flow[:, 0], up_flow[:, 1], down_flow[:, 0], down_flow[:, 1], up_speed, down_speed]
        + [per_origin(np.sin(2 * np.pi * tod)), per_origin(np.cos(2 * np.pi * tod)),
           per_origin(dow), per_origin(dow >= 5)]
        + [prof_target, prof_now, flow[:, 0] - prof_now]
    )
    X = np.stack(cols, axis=-1).astype(np.float32)  # (n, N, F)
    return X.reshape(n * N, len(FEATURE_NAMES))


def targets(flow: np.ndarray, missing: np.ndarray, t_idx: np.ndarray, horizon: int):
    """Raw future flow and a validity mask, flattened like make_features."""
    t = np.asarray(t_idx) + horizon
    return flow[t].reshape(-1), (~missing[t]).reshape(-1)
