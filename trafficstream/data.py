"""Loading PeMS benchmark files (PEMS04 / PEMS08) and the sensor graph.

The .npz files come from the ASTGCN repo (Guo et al., AAAI 2019). Each one has
a single array `data` of shape (T, N, 3): flow, occupancy, speed, sampled every
5 minutes. A zero flow almost always means the detector dropped out, so zeros
are treated as missing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

STEPS_PER_DAY = 288  # 5-minute bins

# start timestamps of each file (from the PeMS export dates used in ASTGCN)
DATASET_START = {
    "PEMS04": "2018-01-01 00:00",
    "PEMS08": "2016-07-01 00:00",
}

FLOW, OCC, SPEED = 0, 1, 2


@dataclass
class TrafficData:
    name: str
    values: np.ndarray            # (T, N, 3) float32, zeros already filled
    missing: np.ndarray           # (T, N) bool, True where raw flow was 0
    timestamps: pd.DatetimeIndex
    adj_in: np.ndarray            # (N, N) row-normalised, upstream -> sensor
    adj_out: np.ndarray           # (N, N) row-normalised, sensor -> downstream
    splits: dict = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return self.values.shape[1]

    @property
    def num_steps(self) -> int:
        return self.values.shape[0]

    @property
    def flow(self) -> np.ndarray:
        return self.values[:, :, FLOW]


def forward_fill(x: np.ndarray, missing: np.ndarray) -> np.ndarray:
    """Causal forward fill along time. Leading gaps get the first good value."""
    x = x.copy()
    T, N = missing.shape
    idx = np.where(~missing, np.arange(T)[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    filled = x[idx, np.arange(N)[None, :]]
    # sensors that start with a gap: back-fill from first valid reading
    first_valid = np.argmax(~missing, axis=0)
    for n in np.where(missing[0])[0]:
        filled[: first_valid[n], n] = x[first_valid[n], n]
    return filled


def build_adjacency(dist_csv: Path, num_nodes: int, sigma_scale: float = 1.0):
    """Gaussian-kernel weights on road distance, kept directional.

    distance.csv lists (from, to, cost) pairs. I keep the direction so the
    features can tell upstream from downstream detectors.
    """
    df = pd.read_csv(dist_csv)
    w = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    sigma = df["cost"].std() * sigma_scale
    for a, b, c in df[["from", "to", "cost"]].itertuples(index=False):
        w[int(a), int(b)] = np.exp(-((c / sigma) ** 2))

    def row_norm(m):
        s = m.sum(axis=1, keepdims=True)
        return np.divide(m, s, out=np.zeros_like(m), where=s > 0)

    adj_out = row_norm(w)        # row i: downstream neighbours of i
    adj_in = row_norm(w.T)       # row i: upstream neighbours of i
    return adj_in, adj_out


def chrono_splits(T: int, train: float = 0.6, val: float = 0.2) -> dict:
    a = int(T * train)
    b = int(T * (train + val))
    return {"train": (0, a), "val": (a, b), "test": (b, T)}


def load_pems(name: str, root: str | Path = "data/raw") -> TrafficData:
    name = name.upper()
    root = Path(root) / name
    raw = np.load(root / f"{name.lower()}.npz", allow_pickle=False)["data"].astype(np.float32)
    missing = raw[:, :, FLOW] <= 0
    values = np.stack([forward_fill(raw[:, :, k], missing) for k in range(3)], axis=-1)
    ts = pd.date_range(DATASET_START[name], periods=raw.shape[0], freq="5min")
    adj_in, adj_out = build_adjacency(root / "distance.csv", raw.shape[1])
    return TrafficData(
        name=name,
        values=values,
        missing=missing,
        timestamps=ts,
        adj_in=adj_in,
        adj_out=adj_out,
        splits=chrono_splits(raw.shape[0]),
    )


def synthetic(num_steps: int = 288 * 21, num_nodes: int = 12, seed: int = 0) -> TrafficData:
    """Small fake dataset with daily/weekly shape. Used by tests and CI only."""
    rng = np.random.default_rng(seed)
    t = np.arange(num_steps)
    tod = (t % STEPS_PER_DAY) / STEPS_PER_DAY
    dow = (t // STEPS_PER_DAY) % 7
    base = 80 + 220 * np.exp(-((tod - 0.33) ** 2) / 0.004) + 180 * np.exp(-((tod - 0.72) ** 2) / 0.006)
    base = base * np.where(dow >= 5, 0.6, 1.0)
    scale = rng.uniform(0.5, 1.5, num_nodes)
    flow = base[:, None] * scale[None, :] + rng.normal(0, 12, (num_steps, num_nodes))
    flow = np.clip(flow, 1, None)
    occ = flow / 1500.0
    speed = np.clip(70 - flow / 12 + rng.normal(0, 2, flow.shape), 5, 80)
    raw = np.stack([flow, occ, speed], axis=-1).astype(np.float32)
    drop = rng.random((num_steps, num_nodes)) < 0.005
    raw[drop, 0] = 0
    missing = raw[:, :, 0] <= 0
    values = np.stack([forward_fill(raw[:, :, k], missing) for k in range(3)], axis=-1)
    # chain graph 0 -> 1 -> 2 ...
    w = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i in range(num_nodes - 1):
        w[i, i + 1] = 1.0
    adj_out = w / np.maximum(w.sum(1, keepdims=True), 1)
    adj_in = w.T / np.maximum(w.T.sum(1, keepdims=True), 1)
    return TrafficData(
        name="SYNTH",
        values=values,
        missing=missing,
        timestamps=pd.date_range("2024-01-01", periods=num_steps, freq="5min"),
        adj_in=adj_in,
        adj_out=adj_out,
        splits=chrono_splits(num_steps),
    )
