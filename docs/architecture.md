# Architecture

[Back to README](../README.md)

## Source map

```
main.py                  launcher — starts the AI server, simulator, and dashboard
train_colab.py           Colab/CLI trainer for Stage-1 and Stage-2 models (supports --install)
│
├── model/
│   ├── layers.py        FocalLoss, GhostBatchNorm, GLUBlock, AttentiveTransformer, TabNet
│   ├── engine.py        Stage-1 per-reading TabNet training, checkpointing, CPU ring buffer
│   └── predictor.py     Stage-2 42-feature Platt-calibrated 7-day Risk TabNet + Stage-1 fallback
│
├── server/
│   ├── ai_server.py     TCP server — receives IoT frames, runs batched inference & alerts
│   ├── alert_engine.py  per-reading debounced Critical alerts and batched predictive alerts
│   ├── api.py           sensor validation, patient detail, health, and context metrics
│   └── device_adapter.py  bridges raw device TCP to the AI server format
│
├── data/
│   ├── logger.py        facade re-exporting sensor, results, and live stores
│   ├── sensor_store.py  SQLite storage for raw sensor_data
│   ├── results_store.py SQLite storage for historical summaries, predictions, and alerts
│   ├── live_store.py    WAL-enabled SQLite storage for live sessions, predictions, and alerts
│   └── generator.py     synthetic patient trajectory generator for training
│
├── iot/
│   └── simulator.py     simulates sensor devices sending full-day vital batches over TCP
│
├── auth/
│   └── db.py            SQLite-backed accounts (Werkzeug salted hashes) and guardian assignments
│
├── ui/
│   └── gui.py           Flask app — serves the dashboard and scoped REST API
│
├── config.py            operational defaults and thresholds
├── constants.py         feature names, label map, bounds, medians, and contiguous NEWS2 rules
├── paths.py             asset paths and persistent runtime data directory (HEARTH_DATA_DIR)
├── hearth_landing.html  landing page
├── hearth_dashboard.html  dashboard markup
├── static/              logo asset, dashboard.css, and dashboard.js
├── tests/               automated unittest suite (19 tests)
├── hearth_tabnet.pth      Stage-1 model checkpoint (loaded from project root)
├── hearth_risk_tabnet.pth Stage-2 risk model checkpoint (loaded from project root)
└── HearthAI.spec        PyInstaller specification
```

## Processes and data flow

- The launcher runs the IoT simulator and AI server as separate subprocesses; Flask runs in a thread in the launcher process.
- Flask REST routes are defined in `ui/gui.py`. `server/api.py` provides synchronous supporting functions and sensor validation.
- Historical alert writes in `data/results_store.py` use a lazily started daemon-thread queue with batched transactions and `atexit` flush. Live tick, prediction, and alert writes in `data/live_store.py` use WAL mode and batched transactions.
- Simulator-to-server messages use a 4-byte big-endian length prefix followed by a JSON payload containing `sim_date` and `readings`. The AI server caps frames at 64 MB (`MAX_MSG_BYTES`), enforces read timeouts, and caps concurrent connections.
- The optional device adapter accepts an unframed JSON object or list, translates vendor field names, and forwards framed messages to the AI server. The launcher does not start this adapter.

To run only the dashboard from the repository root:

```bash
python -m ui.gui --port 8050 --no-browser
```

This does not start the AI server or simulator. The Flask app defaults to `127.0.0.1` (override with `HEARTH_DASHBOARD_HOST`); the AI server defaults to `127.0.0.1:65432`.

## Packaging

`HearthAI.spec` bundles the application modules, HTML pages, `static/` assets (`dashboard.css`, `dashboard.js`, logo), Stage-1 checkpoint (and Stage-2 checkpoint if present in the repo root or `trained_models/`), and the `server/ai_server.py` and `iot/simulator.py` scripts used by the frozen launcher.

Install PyInstaller separately from the application dependencies, then build from the repository root:

```bash
python -m pip install pyinstaller
python -m PyInstaller --clean --noconfirm HearthAI.spec
```

The console executable is written to `dist/HearthAI` (`dist/HearthAI.exe` on Windows). Build on the target operating system.

See [Configuration and runtime data](configuration.md) for database locations and [Model](model.md) for inference behavior.

## API access

Patient API routes require login. Guardian lists, details, alerts, summaries, trends, and health counters include only assigned patients. Admin sessions can access all patients. Public signup creates guardian accounts with validated usernames and rate limiting; the demo admin account is created on app initialization. Assignment, guardian listings, and training status require an admin session. Dashboard training is disabled; `/api/retrain` returns HTTP 410 for admins and starts no worker.
