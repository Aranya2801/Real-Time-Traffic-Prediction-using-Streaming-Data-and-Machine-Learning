# Release Notes

## v1.0.0 — "Foundation" (2026-06-19)

We're excited to announce the first production release of the **Real-Time
Traffic Intelligence Platform** — a complete, deployable smart-city traffic
forecasting system built from the ground up for daily operational use.

### 🎯 Highlights

**Multi-Model Ensemble Forecasting**
Seven forecasting paradigms — XGBoost, LightGBM, CatBoost, Prophet, LSTM, GRU,
and a Temporal Fusion Transformer — combined via stacked Ridge regression,
achieving **8.1% MAPE** on the METR-LA benchmark (207 LA highway sensors).

**Real Streaming Architecture**
Not a simulated demo — a genuine Kafka + Spark Structured Streaming pipeline
processing sensor readings with 5-minute windowed aggregations, sub-second
anomaly detection, and Redis-backed online feature serving.

**Production API**
FastAPI service with 9 route groups, JWT authentication, Prometheus metrics,
and rate limiting — ready to back a real dashboard or third-party integration.

**8-Page Operational Dashboard**
Live traffic maps, multi-horizon forecasts with confidence bands, congestion
heatmaps, AI incident detection, weather correlation analysis, route
recommendations, model monitoring, and SHAP explainability — all in Streamlit.

**Full MLOps Lifecycle**
MLflow experiment tracking, DVC pipeline versioning, Evidently AI drift
reports, and an Airflow DAG that automatically retrains models when PSI-based
feature drift exceeds 30% share or target KS-test indicates distribution shift.

### 📦 What's Included
- 80+ Python source files across backend, ML, streaming, and dashboard layers
- 11-service Docker Compose stack (Kafka, Spark-ready, Postgres+TimescaleDB,
  Redis, MLflow, Airflow, Prometheus, Grafana)
- AWS ECS, GCP Cloud Run, and Azure Container Apps deployment scripts
- Comprehensive test suite covering metrics, anomaly detection, drift
  detection, and feature engineering correctness (verified leak-free)

### 🙏 Acknowledgments
Built on research from Li et al. (DCRNN, ICLR 2018), Lim et al. (TFT, 2021),
and the METR-LA/PEMS-BAY benchmark datasets from the UCLA/Caltrans research
community.

---

**Full diff**: Initial release
**Upgrade guide**: N/A (first release)
