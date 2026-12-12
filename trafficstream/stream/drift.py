"""Page-Hinkley test for an upward shift in the mean of a stream.

The processor feeds it the network-wide error divided by the error expected
at that time of day (measured on the validation period). Raw MAE follows the
daily traffic cycle, so without that normalisation the detector reacts to
every evening peak.
"""
from __future__ import annotations


class PageHinkley:
    def __init__(self, delta: float = 0.05, threshold: float = 5.0, burn_in: int = 288):
        self.delta, self.threshold, self.burn_in = delta, threshold, burn_in
        self.reset()

    def reset(self):
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.cum_min = 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.cum_min = min(self.cum_min, self.cum)
        if self.n < self.burn_in:
            return False
        return (self.cum - self.cum_min) > self.threshold

    @property
    def statistic(self) -> float:
        return self.cum - self.cum_min
