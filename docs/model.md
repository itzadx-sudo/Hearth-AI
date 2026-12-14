# Model

[Back to README](../README.md)

## Two-stage design and inputs

Hearth AI uses a two-stage PyTorch TabNet pipeline (`model/layers.py`), with checkpoints loaded using `torch.load(..., weights_only=True)` and strict schema validation:

- **Stage 1 (`hearth_tabnet.pth`, `model/engine.py`)** — 8-feature per-reading dual-head TabNet classifying each reading as **Healthy**, **Unhealthy**, or **Critical** (`FocalLoss` with class weights 0.1 / 0.3 / 0.6) alongside an auxiliary risk head. Input features: heart rate, systolic BP, diastolic BP, body temperature, SpO2, activity level (`0–5`), Δ heart rate, Δ SpO2. Missing readings are imputed per patient on CPU using a rolling median ring buffer (`DeviceRingBuffer`). The best checkpoint is selected by **Critical F2** (weighting recall 4:1 over precision) to maintain high Critical recall without false-alarm spam.
- **Stage 2 (`hearth_risk_tabnet.pth`, `model/predictor.py`)** — 42-feature 7-day rolling-window TabNet (`output_dim=0`, risk head only) trained with patient-grouped splits and `BCEWithLogitsLoss` to predict whether a patient will experience a **sustained** Critical episode (`critical_count >= DEBOUNCE_THRESHOLD`, default 3 readings in a day) within `LOOKAHEAD_DAYS` (default **2 calendar days**). Features are rate-normalized where applicable (`critical_escalation` uses daily critical rate rather than raw count) and exclude `confidence_trend` so training and live feature distributions match identically.
- **Platt probability calibration** — after selecting the best Stage-2 checkpoint by validation PR-AUC, monotonic Platt scaling (`calib_scale > 0`, `calib_bias`) is fitted on held-out validation logits to remove `pos_weight` logit shift and neural overconfidence without altering ROC-AUC/PR-AUC ranking. The parameters are saved inside `hearth_risk_tabnet.pth` and applied automatically at inference time.
- **GhostBatchNorm** — splits training batches into virtual sub-batches while guarding trailing size-1 chunks.
- **Attention weights** — attention masks are averaged across decision steps and surfaced on the dashboard with human-readable labels for both Stage-1 and Stage-2 features.

The engine selects Apple MPS, then CUDA, then CPU according to availability, while keeping rolling-median imputation on CPU NumPy to avoid MPS `nanmedian` incompatibilities and GPU sync overhead.

## Activity and exertion modeling

Activity intensity is modeled on a `0–5` scale (with `constants.coerce_activity` also mapping string labels such as `sleeping`/`resting` → `0`, `light` → `1`, `moderate` → `2`, `walking`/`active` → `3`, `vigorous` → `4`, `intense` → `5`):

- **Synthetic generator (`data/generator.py`):** night readings (`22:00–05:00`) default to `0`; daytime activity is sampled by frailty profile (`independent`, `managed`, `frail`). Active readings (`activity >= 3`) apply age-scaled Tanaka exertion boosts to HR and BP, while patients entering a pre-crisis prodrome drop to resting (`0`) before exertion boosts are applied. Frail baselines use `spo2_base = (93, 96)` so routine healthy readings do not chronically trip Critical NEWS2 thresholds (`spo2 <= 91`).
- **Clinical NEWS2 scoring (`constants.py`):** active readings (`activity >= 3`) subtract `EXERTION_BIAS_HR` (15 bpm) and `EXERTION_BIAS_SBP` (15 mmHg) before scoring so normal exercise elevation is not misclassified.
- **Stage 1 & Stage 2 models:** Stage 1 ingests `activity` directly; Stage 2 computes `activity_adjusted_hr`, `activity_decline`, `resting_high_hr_days`, and `hr_activity_mismatch` across the 7-day window.

## Risk scores

- When `hearth_risk_tabnet.pth` is available, `PredictionEngine` runs batched calibrated Stage-2 inference over each patient's 7-day summary window (`WINDOW_DAYS = 7`) and flags `HIGH RISK` at `RISK_LABEL_THRESHOLD` (default `0.55`).
- If `hearth_risk_tabnet.pth` is not yet trained/installed, `PredictionEngine` falls back cleanly to Stage-1 `TabNetEngine.predict_risk()` using an isolated temporary ring buffer (never mutating live per-reading buffers).
- Live risk estimates start after `WINDOW_DAYS` (7) ticks using in-memory rolling windows; historical estimates use `daily_summaries`.

## Fallback and alerts

If the Stage-1 model cannot load, the live server falls back to contiguous NEWS2-style clinical severity scoring (`constants.classify_severity`), assigning fixed confidence `0.80` (above the `0.55` downgrade threshold) and uniform attention weights (`1/8` per feature). Risk estimates are unavailable when neither Stage-1 nor Stage-2 is loaded.

The live server uses `server/alert_engine.py` for alerts:
- **Critical alerts** evaluate per-reading classifications in batches and emit after `DEBOUNCE_THRESHOLD` (default 3) consecutive Critical readings, resetting on non-Critical readings or tick gaps. Shown on the dashboard with `% conf`.
- **Predictive alerts** are batch-recorded for `HIGH RISK` model results (`risk_score >= 0.55`). Shown on the dashboard with calibrated `% risk` and the top three translated driving factors.

Live alerts are stored per session in `hearth_live.db` (WAL mode) and read by the dashboard.

See [Training](training.md) for training commands and [Configuration and runtime data](configuration.md) for thresholds and environment variables.
