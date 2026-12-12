"""Figures for the README, built from the CSV/JSON files in results/.

    python -m experiments.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = Path("results")
FIG = RESULTS / "figures"

# fixed colour per model / mode so the same thing is the same colour everywhere
COLORS = {
    "LightGBM": "#257de0", "GRU": "#f47230", "Ridge": "#00b894",
    "Persistence": "#6a4ce2", "HA": "#8c8c8c",
    "static": "#8c8c8c", "bias": "#257de0", "refit": "#00b894", "bias+refit": "#f47230",
}
INK, INK2 = "#191919", "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 150,
})


def offline_mae():
    names = [n for n in ("PEMS08", "PEMS04") if (RESULTS / f"offline_{n}.csv").exists()]
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 3.8), squeeze=False)
    for ax, name in zip(axes[0], names):
        df = pd.read_csv(RESULTS / f"offline_{name}.csv")
        for model in ["HA", "Persistence", "Ridge", "GRU", "LightGBM"]:
            g = df[df.model == model].sort_values("horizon")
            if g.empty:
                continue
            ax.plot(g.horizon * 5, g.MAE, marker="o", ms=5, lw=2, color=COLORS[model], label=model)
        ax.set_title(f"{name} test set", loc="left", color=INK)
        ax.set_xlabel("forecast horizon (minutes)")
        ax.set_ylabel("MAE (vehicles / 5 min)")
        ax.set_xticks([5, 15, 30, 45, 60])
    axes[0][0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "offline_mae_by_horizon.png")
    plt.close(fig)


def stream_drift(horizon=12):
    hourly = pd.read_csv(RESULTS / "stream_hourly.csv")
    ev = json.load(open(RESULTS / "stream_events.json"))["runs"]
    scen = ["demand_shift", "schedule_shift"]
    fig, axes = plt.subplots(len(scen), 1, figsize=(10, 6.2), sharex=True)
    for ax, s in zip(axes, scen):
        info = ev[f"{s}/static"]
        onset_day = (info["onset_step"] - info["test_start"]) / 288
        for mode in ["static", "bias", "refit", "bias+refit"]:
            g = hourly[(hourly.scenario == s) & (hourly["mode"] == mode) & (hourly.horizon == horizon)]
            y = g.MAE.rolling(6, min_periods=1).mean()     # 6-hour smoothing
            ax.plot(g.hour / 24, y, lw=2, color=COLORS[mode], label=mode)
            if mode == "refit":
                for r in ev[f"{s}/{mode}"]["refits"]:
                    if r["horizon"] == horizon:
                        d = (r["step"] - info["test_start"]) / 288
                        ax.axvline(d, color=COLORS[mode], lw=1, ls=":", alpha=0.8)
        ax.axvline(onset_day, color=INK, lw=1.2, ls="--")
        ax.text(onset_day - 0.08, ax.get_ylim()[1] * 0.93, "drift starts", fontsize=9, color=INK, ha="right")
        ax.set_title(f"{s.replace('_', ' ')}  ({5 * horizon}-minute horizon)", loc="left", color=INK)
        ax.set_ylabel("MAE, 6h rolling")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, fontsize=9, bbox_to_anchor=(0.99, 1.0))
    axes[-1].set_xlabel("day of test period  (dotted lines: refits in refit mode)")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "stream_drift_scenarios.png")
    plt.close(fig)


def importance(name="PEMS08", top=12):
    imp = json.load(open(RESULTS / f"feature_importance_{name}.json"))
    hs = [h for h in ("3", "12") if h in imp]
    fig, axes = plt.subplots(1, len(hs), figsize=(10, 3.9), squeeze=False)
    for ax, h in zip(axes[0], hs):
        s = pd.Series(imp[h]).sort_values().tail(top)
        ax.barh(s.index, s.values, color="#257de0", height=0.6)
        ax.set_title(f"{name}, {5 * int(h)} min ahead", loc="left", color=INK)
        ax.set_xlabel("share of total gain")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / f"feature_importance_{name}.png")
    plt.close(fig)


def example_day(name="PEMS08", sensor=None, day=2):
    """Actual vs 15/60-minute LightGBM forecasts for one sensor over one test day."""
    from trafficstream.data import load_pems
    from trafficstream.features import Profile, make_features
    from trafficstream.models import GBMForecaster

    d = load_pems(name)
    a, b = d.splits["train"]
    prof = Profile(d.timestamps[0].dayofweek).fit(d.flow[a:b], d.missing[a:b])
    te0 = d.splits["test"][0]
    if sensor is None:   # busiest sensor, so the peaks are visible
        sensor = int(d.flow[te0:].mean(0).argmax())
    midnight = te0 + (-te0) % 288          # first full calendar day of the test period
    t_target = np.arange(midnight + day * 288, midnight + (day + 1) * 288)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(d.timestamps[t_target], d.flow[t_target, sensor], color=INK, lw=1.6, label="observed")
    for h, c in [(3, "#257de0"), (12, "#f47230")]:
        m = GBMForecaster.load(Path("models") / f"{name}_lgb_h{h}.txt")
        o = t_target - h
        X = make_features(d.values, o, o, h, prof, d.adj_in, d.adj_out)
        p = m.predict(X).reshape(len(o), d.num_nodes)[:, sensor]
        ax.plot(d.timestamps[t_target], p, color=c, lw=1.4, label=f"forecast made {5 * h} min earlier")
    ax.set_title(f"{name} sensor {sensor}, {d.timestamps[t_target[0]]:%a %d %b %Y}", loc="left", color=INK)
    ax.set_ylabel("flow (vehicles / 5 min)")
    ax.legend(loc="lower right", fontsize=9, bbox_to_anchor=(1.0, 1.0), ncol=3)
    import matplotlib.dates as mdates

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    fig.savefig(FIG / "example_day.png")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    offline_mae()
    if (RESULTS / "feature_importance_PEMS08.json").exists():
        importance()
    if (RESULTS / "stream_hourly.csv").exists():
        stream_drift()
    if Path("models/PEMS08_lgb_h12.txt").exists():
        example_day()
    print("figures written to", FIG)
