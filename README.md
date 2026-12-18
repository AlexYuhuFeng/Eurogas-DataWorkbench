# Eurogas Data Workbench

Decoupled European natural gas time-series modeling, probabilistic forecasting, and quantitative research workbench for **EurogasNexus Core**.

## Architecture (Loosely-Coupled Plugin Pattern)

```text
EurogasNexus Core (Bi-Temporal Data & Risk Platform)
   │  GET  /api/research/datasets/{snapshot_id}/download?format=parquet|csv
   ▼
Eurogas Data Workbench (This Repository)
   • Composite Weather Variable (CWV) & thermal inertia features
   • Nonlinear heating/cooling splines + wind/solar residual power load
   • Heteroscedastic quantile forecasting (P10 / P50 / P90) & LightGBM/CatBoost hooks
   • Proper probabilistic scoring rules (Pinball Loss, CRPS, Winkler Score, Purged Walk-Forward CV)
   │  POST /api/research/forecasts/external  (Authorization: Bearer nexus_...)
   ▼
EurogasNexus Core (`forecast_observations` -> NWE Balance, Storage & LNG Optimizers)
```

## Quick Start

```bash
pip install -e ".[dev]"
pytest -q
```
