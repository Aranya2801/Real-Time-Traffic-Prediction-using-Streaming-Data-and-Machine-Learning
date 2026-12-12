"""Masked error metrics, same convention as the DCRNN/ASTGCN code: targets
that were missing in the raw data are left out of every metric."""
from __future__ import annotations

import numpy as np


def _prep(y, p, mask):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    m = np.ones_like(y, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    m &= np.isfinite(y) & np.isfinite(p)
    return y[m], p[m]


def mae(y, p, mask=None) -> float:
    y, p = _prep(y, p, mask)
    return float(np.mean(np.abs(y - p))) if y.size else float("nan")


def rmse(y, p, mask=None) -> float:
    y, p = _prep(y, p, mask)
    return float(np.sqrt(np.mean((y - p) ** 2))) if y.size else float("nan")


def mape(y, p, mask=None) -> float:
    """In percent. Zero targets are excluded (they are the missing ones anyway)."""
    y, p = _prep(y, p, mask)
    keep = y > 0
    if not keep.any():
        return float("nan")
    return float(np.mean(np.abs(y[keep] - p[keep]) / y[keep]) * 100)


def report(y, p, mask=None) -> dict:
    return {"MAE": mae(y, p, mask), "RMSE": rmse(y, p, mask), "MAPE": mape(y, p, mask)}
