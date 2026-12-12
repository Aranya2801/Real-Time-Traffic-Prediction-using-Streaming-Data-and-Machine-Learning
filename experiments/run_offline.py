"""Offline benchmark: every model on the chronological test split.

    python -m experiments.run_offline                 # both datasets
    python -m experiments.run_offline --dataset PEMS08 --skip-gru

Writes results/offline_<DATASET>.csv and saves the LightGBM boosters to
models/ so the stream experiment can reuse them.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trafficstream.config import load_config
from trafficstream.data import load_pems
from trafficstream.features import FEATURE_NAMES, LAGS, Profile, make_features, targets
from trafficstream.metrics import report
from trafficstream.models import GBMForecaster, HistoricalAverage, Persistence, RidgeModel
from trafficstream.models.gru import GRUForecaster

RESULTS = Path("results")
MODELS = Path("models")


def design(d, prof, a, b, h, max_rows=None, rng=None):
    origins = np.arange(max(a, LAGS - 1), b - h)
    if max_rows and len(origins) * d.num_nodes > max_rows:
        k = max_rows // d.num_nodes
        origins = np.sort(rng.choice(origins, k, replace=False))
    X = make_features(d.values, origins, origins, h, prof, d.adj_in, d.adj_out)
    y, m = targets(d.flow, d.missing, origins, h)
    return X, y, m


def run(name, cfg, skip_gru=False):
    rng = np.random.default_rng(42)
    d = load_pems(name)
    tr, va, te = d.splits["train"], d.splits["val"], d.splits["test"]
    prof = Profile(d.timestamps[0].dayofweek).fit(d.flow[slice(*tr)], d.missing[slice(*tr)])
    print(f"\n== {name}: {d.num_nodes} sensors, {d.num_steps} steps, splits {d.splits}")

    rows, importances = [], {}
    gcfg = cfg["gbm"]
    # GRU needs at least the largest horizon; evaluate on the same origins as the others
    max_h = max(cfg["horizons"])
    test_origins = np.arange(te[0], te[1] - max_h)

    for h in cfg["horizons"]:
        Xtr, ytr, mtr = design(d, prof, *tr, h, gcfg["max_train_rows"], rng)
        Xva, yva, mva = design(d, prof, *va, h, gcfg["max_val_rows"], rng)
        Xte = make_features(d.values, test_origins, test_origins, h, prof, d.adj_in, d.adj_out)
        yte, mte = targets(d.flow, d.missing, test_origins, h)

        for model in [Persistence(), HistoricalAverage(), RidgeModel()]:
            model.fit(Xtr, ytr, mtr)
            rows.append({"model": model.name, "horizon": h, **report(yte, model.predict(Xte), mte)})

        t0 = time.time()
        gbm = GBMForecaster(gcfg.get("params")).fit(Xtr, ytr, mtr, Xva, yva, mva)
        fit_s = time.time() - t0
        rows.append({"model": "LightGBM", "horizon": h, **report(yte, gbm.predict(Xte), mte)})
        MODELS.mkdir(exist_ok=True)
        gbm.save(MODELS / f"{name}_lgb_h{h}.txt")
        imp = gbm.booster.feature_importance("gain")
        importances[h] = dict(zip(FEATURE_NAMES, (imp / imp.sum()).round(5).tolist()))
        print(f"  h={h:2d}  LightGBM MAE {rows[-1]['MAE']:.2f}  ({gbm.booster.num_trees()} trees, {fit_s:.0f}s)")

    if not skip_gru:
        g = cfg["gru"]
        gru = GRUForecaster(hidden=g["hidden"], epochs=g["epochs"], batch=g["batch"], lr=g["lr"]).fit(d, prof)
        pred = gru.predict_origins(test_origins)
        for h in cfg["horizons"]:
            yte, mte = targets(d.flow, d.missing, test_origins, h)
            rows.append({"model": "GRU", "horizon": h, **report(yte, pred[:, h - 1], mte)})
        pd.DataFrame(gru.history, columns=["epoch", "train_mae", "val_mae"]).to_csv(
            RESULTS / f"gru_history_{name}.csv", index=False)

    df = pd.DataFrame(rows).round(3)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"offline_{name}.csv", index=False)
    with open(RESULTS / f"feature_importance_{name}.json", "w") as f:
        json.dump(importances, f, indent=1)
    avg = df.groupby("model")[["MAE", "RMSE", "MAPE"]].mean().round(2)
    avg.to_csv(RESULTS / f"offline_{name}_avg12.csv")
    print(df.pivot(index="model", columns="horizon", values="MAE").round(2))
    print("average over all horizons:\n", avg)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--skip-gru", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for name in [args.dataset] if args.dataset else cfg["datasets"]:
        run(name, cfg, args.skip_gru)


if __name__ == "__main__":
    main()
