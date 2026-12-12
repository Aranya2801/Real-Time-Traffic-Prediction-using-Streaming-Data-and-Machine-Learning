"""Prequential stream experiment.

Replays the PEMS08 test period tick by tick through StreamProcessor and
compares three modes:

    static      LightGBM from run_offline, never changes
    bias        + per-sensor exponentially weighted residual correction
    refit       + extra boosting rounds when Page-Hinkley flags drift
    bias+refit  both

on four versions of the test stream:

    natural        the data as recorded
    recalibration  from day 3 of the test period, 25% of detectors report
                   70% of the true flow (a miscalibrated loop detector)
    demand_shift   from day 5, every detector sees 20% more flow
    schedule_shift from day 4, the whole daily pattern runs one hour early
                   (as if working hours moved), so the calendar and profile
                   features the model learned are off by an hour

The three drift scenarios are synthetic. The test window has no event like
them, so I inject them to see how each mode reacts.

    python -m experiments.run_stream
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from trafficstream.config import load_config
from trafficstream.data import FLOW, OCC, STEPS_PER_DAY, load_pems
from trafficstream.features import Profile
from trafficstream.models import GBMForecaster
from trafficstream.stream import InMemoryBroker, StreamProcessor, replay
from trafficstream.stream.replay import TOPIC_READINGS

RESULTS = Path("results")
MODELS = Path("models")


def raw_array(d):
    raw = d.values.copy()
    raw[d.missing, FLOW] = 0
    raw[d.missing, OCC] = 0
    return raw


def inject(raw, scenario, test_start, num_nodes, seed=3):
    raw = raw.copy()
    onset = None
    if scenario == "recalibration":
        onset = test_start + 3 * STEPS_PER_DAY
        bad = np.random.default_rng(seed).choice(num_nodes, num_nodes // 4, replace=False)
        raw[onset:, bad, FLOW] *= 0.7
        raw[onset:, bad, OCC] *= 0.7
    elif scenario == "demand_shift":
        onset = test_start + 5 * STEPS_PER_DAY
        raw[onset:, :, FLOW] *= 1.2
        raw[onset:, :, OCC] *= 1.2
    elif scenario == "schedule_shift":
        onset = test_start + 4 * STEPS_PER_DAY
        shift = 12   # one hour
        raw[onset:-shift] = raw[onset + shift:].copy()
    return raw, onset


def load_models(name, horizons):
    return {h: GBMForecaster.load(MODELS / f"{name}_lgb_h{h}.txt") for h in horizons}


def run_stream(d, raw, prof, models, start, end, **kw):
    broker = InMemoryBroker()
    proc = StreamProcessor(models, prof, d.adj_in, d.adj_out, broker=broker, **kw)
    for _ in replay(raw, d.timestamps, broker, start, end):
        for msg in broker.poll(TOPIC_READINGS):
            proc.process(msg)
    return proc


def error_profile_from(proc, horizons, smooth=13):
    """Expected network MAE per 5-minute slot, circularly smoothed."""
    hist = proc.history_frame()
    out = {}
    for h in horizons:
        g = hist[hist.horizon == h].copy()
        g["slot"] = g.step % STEPS_PER_DAY
        per_slot = (g.groupby("slot").abs_err_sum.sum() / g.groupby("slot").n.sum()).reindex(
            range(STEPS_PER_DAY)).interpolate().bfill().ffill().to_numpy()
        pad = np.concatenate([per_slot[-smooth:], per_slot, per_slot[:smooth]])
        out[h] = np.convolve(pad, np.ones(smooth) / smooth, mode="same")[smooth:-smooth]
    return out


def first_alarm(proc, thresholds):
    hist = proc.history_frame()
    out = {}
    for h, g in hist.groupby("horizon"):
        hit = g[g.ph_stat > thresholds[h]]
        out[int(h)] = int(hit.step.iloc[0]) if len(hit) else None
    return out


def summarise(proc, test_start, test_end, onset):
    hist = proc.history_frame()
    hist = hist[(hist.step >= test_start) & (hist.step < test_end)]
    rows = []
    for h, g in hist.groupby("horizon"):
        r = {"horizon": h, "MAE": g.abs_err_sum.sum() / g.n.sum()}
        if onset is not None:
            pre, post = g[g.step < onset], g[g.step >= onset]
            r["MAE_before"] = pre.abs_err_sum.sum() / pre.n.sum()
            r["MAE_after"] = post.abs_err_sum.sum() / post.n.sum()
        r["refits"] = sum(e["horizon"] == h for e in proc.events)
        rows.append(r)
    return rows


def main():
    cfg = load_config()
    scfg = cfg["stream"]
    name, horizons = scfg["dataset"], scfg["horizons"]
    d = load_pems(name)
    tr, va, te = d.splits["train"], d.splits["val"], d.splits["test"]
    prof = Profile(d.timestamps[0].dayofweek).fit(d.flow[slice(*tr)], d.missing[slice(*tr)])
    raw = raw_array(d)

    # 1. expected error per time of day, from a static replay of the validation period
    val_proc = run_stream(d, raw, prof, load_models(name, horizons), va[0] - STEPS_PER_DAY, va[1])
    err_prof = error_profile_from(val_proc, horizons)

    # 2. how big does the PH statistic get on validation data with no drift?
    calib = run_stream(d, raw, prof, load_models(name, horizons), va[0] - STEPS_PER_DAY, va[1],
                       error_profile=err_prof, drift_cfg=scfg["drift_calib"])
    hist = calib.history_frame()
    ph_val_max = {int(h): float(g.ph_stat.max()) for h, g in hist.groupby("horizon")}
    # threshold = margin x the largest value seen on drift-free validation data,
    # so the detector would not have fired once on the validation period
    drift_cfg = {**scfg["drift"],
                 "threshold": {h: scfg["drift"]["margin"] * v for h, v in ph_val_max.items()}}
    print("PH statistic, max on validation:", ph_val_max, "-> thresholds", drift_cfg["threshold"])

    summary, series, events = [], [], {}
    warm = te[0] - STEPS_PER_DAY      # one day of warm-up so bias terms are not cold
    for scenario in ["natural", "recalibration", "demand_shift", "schedule_shift"]:
        sraw, onset = inject(raw, scenario, te[0], d.num_nodes)
        for mode in ["static", "bias", "refit", "bias+refit"]:
            proc = run_stream(
                d, sraw, prof, load_models(name, horizons), warm, te[1],
                mode=mode, ewm_alpha=scfg["ewm_alpha"], refit_window_days=scfg["refit_window_days"],
                refit_rounds=scfg["refit_rounds"], drift_cfg=drift_cfg, error_profile=err_prof,
            )
            lat = np.array(proc.latency_ms[STEPS_PER_DAY:])
            for r in summarise(proc, te[0], te[1], onset):
                summary.append({"scenario": scenario, "mode": mode, **r,
                                "latency_p50_ms": np.percentile(lat, 50),
                                "latency_p95_ms": np.percentile(lat, 95)})
            h = proc.history_frame()
            h = h[h.step >= te[0]]
            h["hour"] = (h.step - te[0]) // 12
            hourly = h.groupby(["horizon", "hour"])[["abs_err_sum", "n"]].sum().reset_index()
            hourly["MAE"] = hourly.abs_err_sum / hourly.n
            hourly["scenario"], hourly["mode"] = scenario, mode
            series.append(hourly[["scenario", "mode", "horizon", "hour", "MAE"]])
            events[f"{scenario}/{mode}"] = {"onset_step": onset, "test_start": te[0], "refits": proc.events}
            if mode == "static":
                # first step at which a detector with these thresholds would have fired
                events[f"{scenario}/{mode}"]["first_alarm"] = first_alarm(proc, drift_cfg["threshold"])
            print(f"{scenario:14s} {mode:11s} " + "  ".join(
                f"h{r['horizon']}: {r['MAE']:.2f}" for r in summarise(proc, te[0], te[1], onset))
                + f"  refits={len(proc.events)}")

    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(summary).round(3).to_csv(RESULTS / "stream_summary.csv", index=False)
    pd.concat(series).round(3).to_csv(RESULTS / "stream_hourly.csv", index=False)
    with open(RESULTS / "stream_events.json", "w") as f:
        json.dump({"ph_validation_max": ph_val_max, "thresholds": drift_cfg["threshold"], "runs": events}, f, indent=1, default=int)


if __name__ == "__main__":
    main()
