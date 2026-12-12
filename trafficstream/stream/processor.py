"""Stream processor: clean -> buffer -> features -> predict -> score -> adapt.

Each incoming tick (all sensors, one 5-minute interval) goes through:

1. gap filling with the sensor's last good reading
2. a LAGS-long ring buffer
3. scoring of forecasts made h steps ago, now that the truth has arrived
   (prequential, test-then-train evaluation)
4. optional adaptation (mode = static, bias, refit or bias+refit):
     - bias:  per-sensor, per-horizon exponentially weighted residual added
              to the model output
     - refit: when Page-Hinkley flags a rise in normalised error, boost
              extra trees on the last few days of (features, truth) pairs
5. new forecasts for every horizon, published to traffic.predictions
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from ..data import FLOW, STEPS_PER_DAY
from ..features import LAGS, Profile, make_features
from .drift import PageHinkley

TOPIC_PREDICTIONS = "traffic.predictions"


class StreamProcessor:
    def __init__(
        self,
        models: dict,                    # horizon -> model with .predict(X), plus .update(X, y, mask) for refit
        profile: Profile,
        adj_in: np.ndarray,
        adj_out: np.ndarray,
        mode: str = "static",            # static | bias | refit | bias+refit
        ewm_alpha: float = 0.05,
        refit_window_days: int = 7,
        refit_rounds: int = 40,
        drift_cfg: dict | None = None,
        error_profile: dict | None = None,   # horizon -> (288,) expected MAE per slot
        broker=None,
        keep_history: bool = True,
    ):
        assert mode in ("static", "bias", "refit", "bias+refit")
        self.use_bias = "bias" in mode
        self.use_refit = "refit" in mode
        self.models, self.profile = models, profile
        self.adj_in, self.adj_out = adj_in, adj_out
        self.N = adj_in.shape[0]
        self.horizons = sorted(models)
        self.mode, self.alpha = mode, ewm_alpha
        self.refit_rounds = refit_rounds
        self.broker = broker
        self.keep_history = keep_history

        self.buf = np.zeros((LAGS, self.N, 3), dtype=np.float32)
        self.last_good = None
        self.seen = 0
        self.step = None

        self.pending = {h: {} for h in self.horizons}           # target_step -> (pred, X rows)
        self.bias = {h: np.zeros(self.N, dtype=np.float32) for h in self.horizons}
        win = refit_window_days * STEPS_PER_DAY
        self.window = {h: deque(maxlen=win) for h in self.horizons}

        dc = drift_cfg or {}
        self.min_gap = dc.get("min_gap_steps", STEPS_PER_DAY)
        thr = dc.get("threshold", 5.0)   # a number, or {horizon: number}
        self.detectors = {
            h: PageHinkley(dc.get("delta", 0.05), thr[h] if isinstance(thr, dict) else thr,
                           dc.get("burn_in", STEPS_PER_DAY))
            for h in self.horizons
        }
        self.error_profile = error_profile
        self.last_refit = {h: -10**9 for h in self.horizons}

        self.log = []          # per tick, per horizon: step, h, abs err sum, count, ph stat
        self.events = []       # refits
        self.latency_ms = []
        self.latest = {}       # horizon -> latest corrected forecast (N,)

    # ------------------------------------------------------------------ ingest
    def _clean(self, msg) -> tuple[np.ndarray, np.ndarray]:
        raw = np.stack([msg["flow"], msg["occ"], msg["speed"]], axis=-1).astype(np.float32)
        missing = raw[:, FLOW] <= 0
        if self.last_good is None:
            self.last_good = raw.copy()
        filled = np.where(missing[:, None], self.last_good, raw)
        self.last_good = filled
        return filled, missing

    def process(self, msg: dict) -> dict:
        t0 = time.perf_counter()
        step = int(msg["step"])
        if self.step is not None and step != self.step + 1:
            # gap in the feed: treat skipped ticks as missing and carry readings forward
            for s in range(self.step + 1, step):
                self._push(self.last_good)
        self.step = step
        filled, missing = self._clean(msg)
        self._push(filled)
        truth = np.asarray(msg["flow"], dtype=np.float32)

        self._score(step, truth, ~missing)

        out = {}
        if self.seen >= LAGS:
            for h in self.horizons:
                X = make_features(self.buf, np.array([LAGS - 1]), np.array([step]), h,
                                  self.profile, self.adj_in, self.adj_out)
                base = self.models[h].predict(X)
                pred = np.clip(base + self.bias[h], 0, None) if self.use_bias else base
                self.pending[h][step + h] = (base, pred, X)
                self.latest[h] = pred
                out[h] = pred
            if self.broker is not None:
                self.broker.publish(TOPIC_PREDICTIONS, {
                    "origin_step": step, "ts": msg.get("ts"),
                    "forecast": {str(h): p.round(1).tolist() for h, p in out.items()},
                })
        self.latency_ms.append((time.perf_counter() - t0) * 1000)
        return out

    def _push(self, row):
        self.buf = np.roll(self.buf, -1, axis=0)
        self.buf[-1] = row
        self.seen += 1

    # -------------------------------------------------------- score and adapt
    def _score(self, step, truth, valid):
        for h in self.horizons:
            item = self.pending[h].pop(step, None)
            if item is None:
                continue
            base, pred, X = item   # score what was actually published at the origin
            err = np.abs(truth - pred)
            n_ok = int(valid.sum())
            mae_t = float(err[valid].mean()) if n_ok else np.nan

            stat = np.nan
            if self.error_profile is not None and n_ok:
                expected = self.error_profile[h][step % STEPS_PER_DAY]
                alarm = self.detectors[h].update(mae_t / expected)
                stat = self.detectors[h].statistic
                if alarm and self.use_refit and step - self.last_refit[h] >= self.min_gap:
                    self._refit(h, step)

            if self.keep_history:
                self.log.append((step, h, float(err[valid].sum()), n_ok, stat))

            if self.use_bias:
                resid = np.where(valid, truth - base, self.bias[h])
                self.bias[h] = (1 - self.alpha) * self.bias[h] + self.alpha * resid
            if self.use_refit:
                self.window[h].append((X, truth.copy(), valid.copy()))

    def _refit(self, h, step):
        if len(self.window[h]) < STEPS_PER_DAY:
            return
        t0 = time.perf_counter()
        X = np.concatenate([w[0] for w in self.window[h]])
        y = np.concatenate([w[1] for w in self.window[h]])
        m = np.concatenate([w[2] for w in self.window[h]])
        self.models[h].update(X, y, m, extra_rounds=self.refit_rounds)
        # the boosted model now absorbs the shift, so restart the bias from zero
        self.bias[h][:] = 0
        self.detectors[h].reset()
        self.last_refit[h] = step
        self.events.append({"step": step, "horizon": h, "rows": int(m.sum()),
                            "seconds": round(time.perf_counter() - t0, 2)})

    # ------------------------------------------------------------------ util
    def history_frame(self):
        import pandas as pd

        return pd.DataFrame(self.log, columns=["step", "horizon", "abs_err_sum", "n", "ph_stat"])
