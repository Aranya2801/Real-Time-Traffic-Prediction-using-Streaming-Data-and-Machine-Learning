# Contributing to Real-Time Traffic Intelligence Platform

Thank you for your interest in contributing! This project follows production-grade
engineering standards used in real smart-city deployments.

## Development Setup

```bash
git clone https://github.com/yourname/traffic-intelligence.git
cd traffic-intelligence
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install ruff black isort bandit pytest pytest-cov httpx
cp .env.example .env
```

## Code Standards

| Tool | Purpose |
|---|---|
| `ruff` | Linting |
| `black` (line-length 100) | Formatting |
| `isort` | Import ordering |
| `bandit` | Security static analysis |

```bash
ruff check backend/ ml/ streaming/ dashboard/
black backend/ ml/ streaming/ dashboard/ tests/
isort backend/ ml/ streaming/ dashboard/ tests/
```

## Testing Requirements

- Minimum 90% coverage on new code
- New ML models require: unit test for fit/predict + benchmark entry in `research/RESEARCH.md`
- New API endpoints require: test in `tests/api/test_api.py`

```bash
pytest tests/unit -v
pytest tests/api -v
pytest tests/integration -v -m "not slow"
```

## Pull Request Process

1. Fork & branch: `git checkout -b feat/your-feature`
2. Follow code standards
3. Add/update tests
4. Update relevant docs (`docs/`, docstrings, README if user-facing)
5. Open PR describing the problem solved, testing performed, and any benchmarks

## Commit Convention

[Conventional Commits](https://www.conventionalcommits.org/):

```
feat(ml): add Graph WaveNet spatial-temporal model
fix(streaming): resolve Kafka consumer offset commit race condition
docs(api): document /congestion/hotspots query parameters
test(anomaly): add edge case for zero-variance sensor windows
perf(inference): cache feature pipeline transforms for repeated sensors
```

## Areas Open for Contribution

- 🧠 DCRNN / Graph WaveNet implementation (full spatial-temporal GNN)
- 🗺️ Real OSMnx-based route optimization (currently simplified)
- 🌐 Multi-city dataset support beyond LA/Bay Area
- 📱 Mobile dashboard companion
- 🚦 Reinforcement learning signal-timing optimizer
- 🔌 V2X (Vehicle-to-Infrastructure) protocol integration
- 🛰️ Satellite/drone imagery congestion detection
