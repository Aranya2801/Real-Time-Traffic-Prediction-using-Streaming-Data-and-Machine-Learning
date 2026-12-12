"""A small GRU encoder shared by all sensors.

Each sample is one sensor's last hour: flow, speed, occupancy, mean upstream
flow, mean downstream flow and time of day at every step. The decoder is just
an MLP that also sees the historical-average curve for the next hour and
outputs all 12 horizons at once. It is not a graph network; the graph only
enters through the upstream/downstream columns. 12 epochs take about 8
minutes on PEMS08 with 2 CPU threads.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from ..data import FLOW, OCC, SPEED, STEPS_PER_DAY, TrafficData
from ..features import LAGS, Profile

HORIZON = 12


def step_inputs(d: TrafficData) -> np.ndarray:
    """(T, N, 7) per-step input channels, before scaling."""
    flow = d.values[:, :, FLOW]
    up = np.where(d.adj_in.sum(1) > 0, flow @ d.adj_in.T, flow)
    down = np.where(d.adj_out.sum(1) > 0, flow @ d.adj_out.T, flow)
    tod = (np.arange(d.num_steps) % STEPS_PER_DAY) / STEPS_PER_DAY
    tod_s = np.broadcast_to(np.sin(2 * np.pi * tod)[:, None], flow.shape)
    tod_c = np.broadcast_to(np.cos(2 * np.pi * tod)[:, None], flow.shape)
    return np.stack(
        [flow, d.values[:, :, SPEED], d.values[:, :, OCC], up, down, tod_s, tod_c], axis=-1
    ).astype(np.float32)


class GRUNet(nn.Module):
    def __init__(self, n_in: int = 7, hidden: int = 64, horizon: int = HORIZON):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + 2 * horizon, 128), nn.ReLU(), nn.Linear(128, horizon)
        )

    def forward(self, seq, prof_future):
        _, h = self.gru(seq)
        last = seq[:, -1:, 0].expand(-1, prof_future.shape[1])
        z = torch.cat([h[-1], prof_future, last], dim=1)
        # predict a correction on top of the historical-average curve
        return prof_future + self.head(z)


class GRUForecaster:
    name = "GRU"

    def __init__(self, hidden=64, epochs=12, batch=2048, lr=2e-3, patience=3, seed=0, verbose=True):
        self.hidden, self.epochs, self.batch, self.lr = hidden, epochs, batch, lr
        self.patience, self.seed, self.verbose = patience, seed, verbose

    # -- helpers -------------------------------------------------------------
    def _windows(self, origins):
        """Index tensors for (origin, sensor) pairs."""
        o = np.repeat(origins, self.N)
        n = np.tile(np.arange(self.N), len(origins))
        return torch.from_numpy(o), torch.from_numpy(n)

    def _batch(self, o, n):
        lag = o[:, None] - torch.arange(LAGS - 1, -1, -1)[None, :]       # oldest -> newest
        seq = self.inp[lag, n[:, None]]                                   # (B, LAGS, 7)
        fut = o[:, None] + torch.arange(1, HORIZON + 1)[None, :]
        prof = self.prof_s[fut, n[:, None]]                               # (B, H)
        return seq, prof, fut

    # -- api -----------------------------------------------------------------
    def fit(self, d: TrafficData, profile: Profile):
        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        self.N = d.num_nodes
        a, b = d.splits["train"]
        inp = step_inputs(d)
        self.mu = inp[a:b].reshape(-1, inp.shape[-1]).mean(0)
        self.sd = inp[a:b].reshape(-1, inp.shape[-1]).std(0) + 1e-6
        self.mu[5:], self.sd[5:] = 0.0, 1.0               # time-of-day already in [-1, 1]
        self.fmu, self.fsd = float(self.mu[0]), float(self.sd[0])
        self.inp = torch.from_numpy((inp - self.mu) / self.sd)
        prof_all = profile.lookup(np.arange(d.num_steps + HORIZON))
        self.prof_s = torch.from_numpy(((prof_all - self.fmu) / self.fsd).astype(np.float32))
        y = (d.flow - self.fmu) / self.fsd
        self.y = torch.from_numpy(np.concatenate([y, np.zeros((HORIZON, self.N))]).astype(np.float32))
        miss = np.concatenate([d.missing, np.ones((HORIZON, self.N), bool)])
        self.valid = torch.from_numpy(~miss)

        tr = np.arange(a + LAGS - 1, b - HORIZON)
        va_a, va_b = d.splits["val"]
        va = np.arange(va_a, va_b - HORIZON)

        self.net = GRUNet(hidden=self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)
        best, best_state, bad = np.inf, None, 0
        self.history = []
        for ep in range(self.epochs):
            t0 = time.time()
            self.net.train()
            o, n = self._windows(tr)
            perm = torch.randperm(len(o))
            tot, cnt = 0.0, 0
            for i in range(0, len(perm), self.batch):
                idx = perm[i : i + self.batch]
                seq, prof, fut = self._batch(o[idx], n[idx])
                target = self.y[fut, n[idx][:, None]]
                m = self.valid[fut, n[idx][:, None]].float()
                pred = self.net(seq, prof)
                loss = ((pred - target).abs() * m).sum() / m.sum().clamp(min=1)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                tot += loss.item() * len(idx)
                cnt += len(idx)
            sched.step()
            val_mae = self._mae(va)
            self.history.append((ep, tot / cnt * self.fsd, val_mae))
            if self.verbose:
                print(f"  epoch {ep:2d}  train MAE {tot / cnt * self.fsd:6.2f}  val MAE {val_mae:6.2f}  ({time.time() - t0:.0f}s)")
            if val_mae < best - 0.01:
                best, bad = val_mae, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict_origins(self, origins) -> np.ndarray:
        """Returns (len(origins) * N, HORIZON) flow predictions."""
        self.net.eval()
        o, n = self._windows(np.asarray(origins))
        out = []
        for i in range(0, len(o), 8192):
            seq, prof, _ = self._batch(o[i : i + 8192], n[i : i + 8192])
            out.append(self.net(seq, prof))
        return np.clip(torch.cat(out).numpy() * self.fsd + self.fmu, 0, None)

    @torch.no_grad()
    def _mae(self, origins) -> float:
        p = self.predict_origins(origins)
        o, n = self._windows(origins)
        fut = o[:, None] + torch.arange(1, HORIZON + 1)[None, :]
        y = self.y[fut, n[:, None]].numpy() * self.fsd + self.fmu
        m = self.valid[fut, n[:, None]].numpy()
        return float(np.abs(p - y)[m].mean())
