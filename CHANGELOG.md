# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/), versioning per [SemVer](https://semver.org/).

## [1.0.0] — 2026-06-19

### Added
- Core ensemble forecasting pipeline (XGBoost, LightGBM, CatBoost, Prophet, LSTM, GRU, TFT)
- Stacked ensemble with Ridge meta-model
- Multi-horizon forecasting: 15min, 30min, 1h, 6h, 24h
- Apache Kafka real-time streaming producer/consumer
- PySpark structured streaming aggregation job
- FastAPI backend with JWT auth, rate limiting, Prometheus metrics
- 8-page Streamlit dashboard (Live Traffic, Forecasting, Congestion, Incidents,
  Weather Impact, Route Intelligence, Model Monitoring, Explainability)
- SHAP-based explainability module
- PSI/KS-test drift detection with Evidently AI integration
- Airflow DAG for automated drift-triggered retraining
- Docker Compose full-stack orchestration (11 services)
- AWS/GCP/Azure deployment configurations
- METR-LA and PEMS-BAY dataset loaders
- Synthetic data generator for zero-setup development
- Comprehensive test suite (unit, API, integration)
- Research documentation with literature review (DCRNN, STGCN, TFT references)

### Benchmark Results (METR-LA)
- Ensemble: MAE=2.73, RMSE=5.18, MAPE=8.1%, R²=0.763

## [Unreleased]

### Planned
- Graph Neural Network (DCRNN) implementation
- Reinforcement learning signal timing optimizer
- Kubernetes Helm charts
- Multi-city dataset expansion
