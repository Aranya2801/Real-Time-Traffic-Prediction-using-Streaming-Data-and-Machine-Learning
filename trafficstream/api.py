"""Small HTTP front end over a running StreamProcessor.

    uvicorn trafficstream.api:app --port 8000

On startup it loads the PEMS08 LightGBM models (run experiments/run_offline.py
first) and replays the test period in a background thread at SPEEDUP x real
time (default 60, so one tick every 5 seconds).
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Query

from .data import STEPS_PER_DAY
from .stream.processor import StreamProcessor


class State:
    proc: StreamProcessor | None = None
    thread: threading.Thread | None = None
    stop = threading.Event()


def _default_runner():
    from pathlib import Path

    from .data import load_pems
    from .features import Profile
    from .models import GBMForecaster
    from .stream import make_broker, replay
    from .stream.replay import TOPIC_READINGS

    name = os.environ.get("DATASET", "PEMS08")
    speedup = float(os.environ.get("SPEEDUP", "60"))
    mode = os.environ.get("MODE", "bias")
    d = load_pems(name)
    a, b = d.splits["train"]
    prof = Profile(d.timestamps[0].dayofweek).fit(d.flow[a:b], d.missing[a:b])
    models = {h: GBMForecaster.load(Path("models") / f"{name}_lgb_h{h}.txt") for h in (3, 12)}
    broker = make_broker()
    State.proc = StreamProcessor(models, prof, d.adj_in, d.adj_out, mode=mode, broker=broker,
                                 keep_history=True)
    raw = d.values.copy()
    raw[d.missing, 0] = 0
    start, end = d.splits["test"]

    def loop():
        for _ in replay(raw, d.timestamps, broker, start, end, speedup=speedup):
            for msg in broker.poll(TOPIC_READINGS):
                State.proc.process(msg)
            if State.stop.is_set():
                break

    return loop


def create_app(processor: StreamProcessor | None = None, runner=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if processor is not None:
            State.proc = processor
        else:
            loop = (runner or _default_runner)()
            State.stop.clear()
            State.thread = threading.Thread(target=loop, daemon=True)
            State.thread.start()
        yield
        State.stop.set()

    app = FastAPI(title="trafficstream", version="0.3.0", lifespan=lifespan)

    def proc() -> StreamProcessor:
        if State.proc is None:
            raise HTTPException(503, "processor not started")
        return State.proc

    @app.get("/health")
    def health():
        p = State.proc
        return {"status": "ok" if p is not None else "starting",
                "last_step": None if p is None else p.step,
                "ticks_seen": 0 if p is None else p.seen}

    @app.get("/forecast")
    def forecast_all(horizon: int = Query(3, description="steps ahead, 1 step = 5 min")):
        p = proc()
        if horizon not in p.latest:
            raise HTTPException(404, f"no forecast for horizon {horizon} yet (have {sorted(p.latest)})")
        return {"origin_step": p.step, "horizon": horizon,
                "flow": np.round(p.latest[horizon], 1).tolist()}

    @app.get("/forecast/{sensor_id}")
    def forecast_sensor(sensor_id: int):
        p = proc()
        if not 0 <= sensor_id < p.N:
            raise HTTPException(404, f"sensor must be in [0, {p.N - 1}]")
        if not p.latest:
            raise HTTPException(404, "buffer still filling, try again in a minute")
        return {"sensor": sensor_id, "origin_step": p.step,
                "forecast": {f"{5 * h}min": round(float(v[sensor_id]), 1) for h, v in p.latest.items()}}

    @app.get("/stats")
    def stats():
        p = proc()
        out = {"mode": p.mode, "refits": p.events, "horizons": {}}
        lat = np.array(p.latency_ms[-STEPS_PER_DAY:]) if p.latency_ms else np.array([0.0])
        out["latency_ms"] = {"p50": round(float(np.percentile(lat, 50)), 2),
                             "p95": round(float(np.percentile(lat, 95)), 2)}
        recent = p.log[-len(p.horizons) * STEPS_PER_DAY:]
        for h in p.horizons:
            rows = [r for r in recent if r[1] == h]
            n = sum(r[3] for r in rows)
            out["horizons"][str(h)] = {"mae_last_24h": round(sum(r[2] for r in rows) / n, 2) if n else None}
        return out

    return app


app = create_app()
