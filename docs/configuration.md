# Configuration and runtime data

[Back to README](../README.md)

## Defaults

`config.py` contains network defaults, inference thresholds, ring-buffer settings, context thresholds, and Stage-1 / Stage-2 training defaults:

```python
SERVER_PORT               = 65432
DEVICE_ADAPTER_PORT       = 65431
DASHBOARD_PORT            = 8050
MAX_MSG_BYTES             = 64 * 1024 * 1024
DEFAULT_READINGS_PER_HOUR = 12
LOW_CONFIDENCE_THRESHOLD  = 0.55   # live Critical predictions below this become Unhealthy
CRITICAL_CONF_THRESHOLD   = 0.55   # confidence floor for highlighting Critical patients
RISK_LABEL_THRESHOLD      = 0.55   # model & dashboard threshold for HIGH RISK
PREDICT_EVERY_N           = 1      # live risk inference cadence after WINDOW_DAYS ticks
DEBOUNCE_THRESHOLD        = 3      # consecutive Critical readings per alert
WINDOW_DAYS               = 7      # rolling lookback window for Stage-2 & fallback risk
LOOKAHEAD_DAYS            = 2      # calendar-day Critical lookahead for training labels
```

Both backend summaries and frontend highlights share `RISK_LABEL_THRESHOLD` (served via `/api/overview` and `/api/live`).

## Environment variables

| Variable | Purpose |
| --- | --- |
| `HEARTH_LIVE_MODE` | Set to `1` for live server storage and live simulation; the launcher sets it automatically |
| `LIVE_N_PATIENTS` | Live simulator patient count, default `50`; set from the launcher prompt |
| `LIVE_READINGS_PER_HOUR` | Simulated readings per patient per hour (`1`–`24`), default `12`; set from the launcher prompt |
| `LIVE_TICK_SECONDS` | Live simulator seconds per simulated day, default `2.0`; set from the launcher prompt |
| `HEARTH_DATA_DIR` | Override the persistent runtime data directory (useful for isolated testing) |
| `HEARTH_SENSOR_DB` | Override the sensor database used by `data/sensor_store.py` and the trainers |
| `HEARTH_DASHBOARD_HOST` | Bind host for the Flask dashboard, default `127.0.0.1` |
| `HEARTH_SESSION_KEY` | Flask session signing key; otherwise a random key is generated on startup |

`constants.py` defines feature names, vital bounds, label mapping, fallback medians, activity coercion, and contiguous NEWS2 + geriatric severity rules.

## Runtime data

`paths.py` lazily creates the persistent data directory and copies bundled files there only when no runtime copy exists:

| Platform | Default data directory |
| --- | --- |
| macOS | `~/Library/Application Support/HearthAI/` |
| Windows | `%APPDATA%\HearthAI\` (home directory fallback if `APPDATA` is unset) |
| Linux / other | `~/.hearthai/` |

Runtime files include `hearth_tabnet.pth` (Stage-1), `hearth_risk_tabnet.pth` (Stage-2, optional — falls back to Stage-1 if absent), `hearth_sensor.db`, `hearth_results.db`, `hearth_live.db`, and `user.db`. An existing runtime checkpoint takes precedence over a bundled checkpoint.

See [Training](training.md#standalone-commands) for the stop, train, and restart procedure.
