# Model

[Back to README](../README.md)

## Two-stage design and inputs

Hearth AI uses a two-stage PyTorch TabNet pipeline (`model/layers.py`), with checkpoints loaded using `torch.load(..., weights_only=True)` and strict schema validation:

- **Stage 1 (`hearth_tabnet.pth`, `model/engine.py`)** — 8-feature per-reading dual-head TabNet classifying each reading as **Healthy**, **Unhealthy**, or **Critical** (`FocalLoss` with class weights 0.1 / 0.3 / 0.6) alongside an auxiliary risk head. Input features: heart rate, systolic BP, diastolic BP, body temperature, SpO2, activity level, Δ heart rate, Δ SpO2. Missing readings are imputed per patient on CPU using a rolling median ring buffer (`DeviceRingBuffer`).
- **Stage 2 (`hearth_risk_tabnet.pth`, `model/predictor.py`)** — 43-feature 7-day rolling-window TabNet (`output_dim=0`, risk head only) trained with patient-grouped splits and `BCEWithLogitsLoss` to predict whether a patient will experience a Critical event within `LOOKAHEAD_DAYS` (default **2 calendar days**).
- **GhostBatchNorm** — splits training batches into virtual sub-batches while guarding trailing size-1 chunks.
- **Attention weights** — attention masks are averaged across decision steps and surfaced on the dashboard with human-readable labels for both Stage-1 and Stage-2 features.

The engine selects Apple MPS, then CUDA, then CPU according to availability, while keeping rolling-median imputation on CPU NumPy to avoid MPS `nanmedian` incompatibilities and GPU sync overhead.

## Risk scores

- When `hearth_risk_tabnet.pth` is available, `PredictionEngine` runs batched Stage-2 inference over each patient's 7-day summary window (`WINDOW_DAYS = 7`) and flags `HIGH RISK` at `RISK_LABEL_THRESHOLD` (default `0.55`).
- If `hearth_risk_tabnet.pth` is not yet trained/installed, `PredictionEngine` falls back cleanly to Stage-1 `TabNetEngine.predict_risk()` using an isolated temporary ring buffer (never mutating live per-reading buffers).
- Live risk estimates start after `WINDOW_DAYS` (7) ticks using in-memory rolling windows; historical estimates use `daily_summaries`.

## Fallback and alerts

If the Stage-1 model cannot load, the live server falls back to contiguous NEWS2-style clinical severity scoring (`constants.classify_severity`), assigning fixed confidence `0.80` (above the `0.55` downgrade threshold) and uniform attention weights (`1/8` per feature). Risk estimates are unavailable when neither Stage-1 nor Stage-2 is loaded.

The live server uses `server/alert_engine.py` for alerts:
- **Critical alerts** evaluate per-reading classifications in batches and emit after `DEBOUNCE_THRESHOLD` (default 3) consecutive Critical readings, resetting on non-Critical readings or tick gaps.
- **Predictive alerts** are batch-recorded for `HIGH RISK` model results.

Live alerts are stored per session in `hearth_live.db` (WAL mode) and read by the dashboard.

See [Training](training.md) for training commands and [Configuration and runtime data](configuration.md) for thresholds and environment variables.
