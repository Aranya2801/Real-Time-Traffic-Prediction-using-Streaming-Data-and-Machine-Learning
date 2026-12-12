# Real-time traffic prediction on streaming sensor data

Short-term traffic flow forecasting (5 to 60 minutes ahead) for highway loop
detectors, built to run on a live feed rather than a fixed test file. The
PeMS benchmark data is replayed tick by tick through a stream processor that
cleans the readings, builds features from a one-hour ring buffer, publishes
forecasts and scores them once the real values arrive. On top of that it can
adapt online, either with a cheap per-sensor bias correction or by boosting
extra trees when a drift detector fires.

I wanted answers to two questions:

1. With careful features, how close does a gradient-boosted model get to the
   graph neural networks usually reported on PEMS04/PEMS08?
2. When the data changes under a deployed model (a sensor fault, a rise in
   demand, peak hours moving), which kind of online adaptation is worth it,
   and what does it cost when nothing has changed?

Everything below comes from the scripts in `experiments/`, and the raw
numbers are in `results/`.

![one day of forecasts](results/figures/example_day.png)

## Data

| | PEMS08 | PEMS04 |
|---|---|---|
| Area | San Bernardino, CA | San Francisco Bay Area |
| Detectors | 170 | 307 |
| Period | Jul 1 - Aug 31, 2016 | Jan 1 - Feb 28, 2018 |
| Interval | 5 min | 5 min |
| Channels | flow, occupancy, speed | flow, occupancy, speed |

Both files come from Caltrans PeMS as packaged by the ASTGCN authors (Guo et
al., 2019); `scripts/download_data.py` fetches them. I use the usual
chronological 60/20/20 train/validation/test split, so the test set is the
last ~12 days. A flow of zero means the detector dropped out (0.35% of PEMS08,
1.6% of PEMS04). Those readings are forward-filled when used as inputs and
left out of every metric, which is the convention in the DCRNN/ASTGCN code.

## How it works

```
 replay.py                  processor.py                                   api.py
 ---------                  ------------                                   ------
 dataset  --tick-->  [traffic.readings] --> fill gaps --> 12-step buffer
 (one msg per                                                |
  5 minutes,                                       make_features()  (same function as training)
  all sensors)                                               |
                                    LightGBM per horizon  +  bias term (optional)
                                                             |
                                 [traffic.predictions] <-----+-----> /forecast, /stats
                                                             |
                     h steps later: score vs truth, update bias, feed Page-Hinkley
                                                             |
                                    drift alarm --> boost 40 trees on the last 7 days (optional)
```

The broker is in-memory by default, so a full replay is deterministic and runs
in one process. `KAFKA_BOOTSTRAP=host:9092` swaps in a Kafka producer and
consumer with the same interface (`docker-compose.yml` starts a single-node
broker for that).

Features for each sensor and forecast origin (34 in total):

- flow for the last 12 intervals, speed and occupancy for the last 3
- one-hour mean, standard deviation and last change of flow
- weighted mean flow and speed of upstream and downstream detectors (the
  road graph from `distance.csv`, Gaussian kernel on distance, direction kept)
- time of day and day of week of the target interval
- the sensor's historical average flow for the target interval (weekday,
  Saturday or Sunday curve, fitted on training data only) and how far the
  current flow is from its own historical average

The streaming path calls the same `make_features` function on its 12-step
buffer as training does on the whole array. `tests/test_features.py` replays
a stream and checks that the two sets of rows match. That test caught a real
bug early on: the replay rounded values before sending them, which shifted the
streamed features away from the training ones.

Models:

- Persistence: next value equals the last one
- HA: the historical-average curve on its own
- Ridge on the same 34 features
- LightGBM, one model per horizon (direct strategy), L1 objective, early
  stopping on the validation split
- GRU: a small recurrent encoder shared by all sensors (inputs: flow,
  speed, occupancy, upstream and downstream flow, time of day), with an MLP
  head that corrects the historical-average curve for all 12 horizons at once

## Results

### Offline benchmark

Test-set MAE / RMSE / MAPE, averaged over the 12 horizons (5 to 60 min), so
the protocol matches Table 1 of the AGCRN paper (Bai et al., 2020):

| | PEMS08 MAE | RMSE | MAPE | PEMS04 MAE | RMSE | MAPE |
|---|---|---|---|---|---|---|
| HA (historical average) | 25.09 | 40.54 | 15.73% | 27.14 | 43.07 | 18.59% |
| Persistence | 25.27 | 37.74 | 15.55% | 31.54 | 47.44 | 21.53% |
| Ridge | 16.68 | 26.02 | 10.53% | 20.74 | 32.67 | 14.80% |
| GRU | 15.23 | 24.48 | 9.99% | 19.55 | 31.26 | 13.94% |
| **LightGBM** | **14.52** | **23.94** | **9.37%** | **19.34** | **31.09** | 13.35% |
| *reported in Bai et al. (2020):* | | | | | | |
| DCRNN | 16.82 | 26.36 | 10.92% | 21.22 | 33.44 | 14.17% |
| STSGCN | 17.13 | 26.86 | 10.96% | 21.19 | 33.65 | 13.90% |
| AGCRN | 15.95 | 25.22 | 10.09% | 19.83 | 32.26 | **12.97%** |

By horizon, PEMS08:

| | 15 min MAE | RMSE | MAPE | 30 min MAE | RMSE | MAPE | 60 min MAE | RMSE | MAPE |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 19.56 | 29.72 | 11.90% | 24.25 | 36.63 | 14.87% | 34.69 | 50.46 | 21.61% |
| Ridge | 15.33 | 23.84 | 9.73% | 16.69 | 26.13 | 10.53% | 18.52 | 28.97 | 11.64% |
| GRU | 14.31 | 22.79 | 9.47% | 15.22 | 24.56 | 9.93% | 16.73 | 27.09 | 10.97% |
| LightGBM | 13.52 | 22.18 | 8.74% | 14.56 | 24.10 | 9.40% | 15.95 | 26.40 | 10.30% |

![MAE by horizon](results/figures/offline_mae_by_horizon.png)

Feature ablation for LightGBM on PEMS08 (`experiments/run_ablation.py`),
test MAE / RMSE:

| features | 15 min | 60 min |
|---|---|---|
| all 34 | 13.51 / 22.17 | 15.94 / 26.43 |
| without speed and occupancy (flow only) | 13.61 / 22.28 | 16.06 / 26.58 |
| without upstream/downstream features | 13.68 / 22.35 | 16.19 / 26.71 |
| without historical-average features | 13.71 / 22.87 | 17.39 / 29.35 |
| without historical-average and calendar features | 15.38 / 25.05 | 22.64 / 36.49 |

A few things stand out:

- LightGBM with hand-built features beats the graph models from the AGCRN
  table on MAE and RMSE for both datasets (not on MAPE for PEMS04). My model
  also sees speed and occupancy, which those models do not, but the ablation
  shows that is worth only about 0.1 MAE. Most of the gap comes from knowing
  what time it is: the historical-average curve plus calendar features. Taking
  both out raises the 60-minute MAE from 15.94 to 22.64. The road graph helps
  less than I expected (0.2 to 0.3 MAE), probably because each detector's own
  history already says most of what its neighbours would.
- Newer transformer models report lower errors again (PDFormer, Jiang et al.
  2023, reports an average MAE around 13.6 on PEMS08), so this is a strong
  baseline, not a new state of the art. The comparison also uses their
  published numbers rather than my own runs of their code.
- The GRU lands between Ridge and LightGBM on both datasets. It has no real
  graph layer (neighbours enter only as two input channels), and I did not
  tune it much.
- What the model relies on changes with the horizon. At 15 minutes the most
  recent flow readings carry most of LightGBM's split gain (the last value
  alone has 41%). At 60 minutes the historical-average curve has 68% of the
  gain and recent readings matter much less
  (`results/feature_importance_PEMS08.json`).

![feature importance](results/figures/feature_importance_PEMS08.png)

### Streaming and drift

The stream experiment (`experiments/run_stream.py`) replays the PEMS08 test
period one 5-minute tick at a time, after one day of warm-up, and scores each
15- and 60-minute forecast when its target interval arrives. With the model
left static, the streamed MAE is 13.51 at 15 minutes and 15.96 at 60 minutes.
Offline evaluation on the same days gives 13.52 and 15.95, so running through
the stream processor costs nothing in accuracy. `test_static_stream_equals_offline`
checks this on synthetic data.

Four modes:

- static: the offline LightGBM, never changed
- bias: adds an exponentially weighted per-sensor residual (alpha 0.05)
  to every forecast
- refit: a Page-Hinkley detector watches the network error divided by the
  error expected at that time of day; when it fires, LightGBM gets 40 more
  trees fitted on the last 7 days of streamed (features, truth) pairs
- bias+refit: both

The detector threshold is not hand-picked. I replay the validation period,
take the largest statistic the detector reaches there (24.4 at 15 minutes,
76.7 at 60 minutes) and set the threshold 20% above it. So by construction it
never fires on the validation data.

The test period itself has no notable event, so I also injected three kinds
of drift (all synthetic, applied to both the inputs and the truth):

- recalibration: from day 3, a quarter of the detectors report 70% of
  their real flow
- demand shift: from day 5, all flows are 20% higher
- schedule shift: from day 4, the daily pattern runs one hour early

MAE after the drift starts (whole test period for "natural"), 15 min / 60 min:

| mode | natural | recalibration | demand shift | schedule shift |
|---|---|---|---|---|
| static | 13.51 / 15.96 | 13.16 / 16.68 | 19.56 / 26.22 | 18.23 / 27.83 |
| bias | 13.67 / 16.83 | 13.10 / 16.74 | 18.43 / 24.32 | 17.74 / 30.13 |
| refit | 13.51 / 15.96 | 13.16 / 16.68 | 18.99 / 25.20 | 16.51 / 24.22 |
| bias+refit | 13.67 / 16.83 | 13.10 / 16.74 | 18.32 / 23.87 | 16.48 / 26.32 |

![drift scenarios](results/figures/stream_drift_scenarios.png)

What I take from this:

- Detector-triggered refitting costs nothing when nothing changes. The
  detector never fired on the natural or recalibration streams, so the refit
  mode gave exactly the static numbers there. After the schedule shift it
  cut the 60-minute error by 13% (27.83 to 24.22), and after the demand shift
  by 4%.
- The always-on bias correction is a bad default. On the unchanged
  stream it makes 60-minute forecasts 5% worse. The residual it adds is from
  forecasts made an hour earlier, and traffic has moved on since then. It
  does help with a plain level change (demand shift) and hurts when the shape
  of the day changes (schedule shift, +8% at 60 minutes).
- A miscalibrated detector is mostly harmless for this model. The lag
  features already carry each sensor's new level, so the forecast follows
  it. Error rose a little at 60 minutes, where the model leans on the
  historical curve, but never enough to trip the detector. That is the right
  call here, but it also means a slow sensor fault would go unnoticed by this
  check alone.
- Detection takes hours, not minutes. From the static runs, the first
  alarm came 2.5 h (15-minute model) and 13 h (60-minute model) after the
  demand shift, and 7.7 h and 12 h after the schedule shift. The 60-minute
  threshold is higher because its error is noisier on validation data.
- Refitting a model once is not enough when the change is big. For the
  schedule shift the refit mode fired 11 times, about once a day
  (`min_gap_steps` = one day), because the 7-day window still holds mostly
  pre-shift data after the first refit. Each refit took 22 to 44 s.

Processing one tick (170 sensors, features plus two LightGBM models, scoring
and bias update) took 50 to 70 ms at the median and under 90 ms at the 95th
percentile in every run, against a 5-minute budget. Nearly all of it is tree
evaluation; building the features takes about 0.3 ms.

## Limitations

- The drift events are injected. PeMS has real ones (detector faults,
  construction, holidays), but the 12-day test windows here contain nothing
  big enough to study, and two months of data is too short for seasonal drift.
- Replay is faster than real time, and the refit runs inside the processing
  loop. In a real deployment the refit would run in the background while the
  old model keeps serving.
- One random seed for the GRU and one subsample of training rows for
  LightGBM. I have not run a multi-seed study, so I would not read much into
  differences smaller than about 0.2 MAE.
- Comparisons with published numbers use their reported figures, not my own
  re-runs of their code.

## Running it

```bash
pip install -r requirements.txt
python scripts/download_data.py        # ~50 MB into data/raw/

python -m experiments.run_offline      # all models, both datasets
python -m experiments.run_ablation     # feature groups, PEMS08
python -m experiments.run_stream       # replay + drift scenarios, PEMS08
python -m experiments.make_figures

python -m pytest                       # 17 tests on synthetic data, under a minute
```

On Windows, the same commands work in PowerShell (`make` targets are only
shortcuts). The offline run trains 12 LightGBM models per dataset plus the
GRU. On a 2-core CPU that took about 30 minutes for PEMS08 and 45 for PEMS04;
the stream experiment takes about an hour because it replays the test period
16 times.

To serve forecasts while a replay runs:

```bash
uvicorn trafficstream.api:app --port 8000
# GET /forecast/42       15 and 60 minute forecast for sensor 42
# GET /forecast?horizon=3
# GET /stats             rolling 24 h MAE, latency, refits
```

`SPEEDUP` (default 60x), `MODE` (static, bias, refit, bias+refit) and
`KAFKA_BOOTSTRAP` are read from the environment.

## Layout

```
trafficstream/
  data.py          loading, gap filling, sensor graph, splits, synthetic data for tests
  features.py      historical-average profile and make_features()
  metrics.py       masked MAE / RMSE / MAPE
  models/          baselines, LightGBM, GRU
  stream/          broker (memory / Kafka), replay, processor, Page-Hinkley
  api.py           FastAPI app
experiments/       run_offline, run_ablation, run_stream, make_figures
configs/           default.yaml, the settings behind results/
results/           CSV/JSON outputs and figures
tests/
```

## References

- Guo, S. et al. (2019). Attention based spatial-temporal graph convolutional
  networks for traffic flow forecasting. AAAI. (source of the PEMS04/08 files)
- Li, Y. et al. (2018). Diffusion convolutional recurrent neural network:
  data-driven traffic forecasting. ICLR.
- Song, C. et al. (2020). Spatial-temporal synchronous graph convolutional
  networks. AAAI.
- Bai, L. et al. (2020). Adaptive graph convolutional recurrent network for
  traffic forecasting. NeurIPS. arXiv:2007.02842
- Jiang, J. et al. (2023). PDFormer: propagation delay-aware dynamic
  long-range transformer for traffic flow prediction. AAAI.
- Page, E. S. (1954). Continuous inspection schemes. Biometrika 41(1/2).
- Gama, J. et al. (2014). A survey on concept drift adaptation. ACM Computing
  Surveys 46(4).

## License

MIT
