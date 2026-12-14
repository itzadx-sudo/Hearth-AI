from __future__ import annotations

import math
import os
import sys
import threading
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
for _dir in (ROOT_DIR, BASE_DIR):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

from config import (
    DEBOUNCE_THRESHOLD,
    LOOKAHEAD_DAYS,
    RISK_CONFIDENCE_THRESHOLD,
    RISK_LABEL_THRESHOLD,
    RISK_MODEL_BATCH_SIZE,
    RISK_MODEL_EPOCHS,
    RISK_MODEL_LR,
    RISK_MODEL_WEIGHT_DECAY,
    WINDOW_DAYS,
)
from constants import VITALS, coerce_activity
from model.engine import DEVICE, TabNetEngine, derive_severity_vectorized, get_engine
from model.layers import TabNet
from paths import _path

RISK_CHECKPOINT_PATH = _path("hearth_risk_tabnet.pth")

_SEQ_VITALS: List[str] = list(VITALS)

_SEQ_COL_MAP: Dict[str, List[str]] = {
    "heart_rate":   ["avg_heart_rate",  "heart_rate"],
    "systolic_bp":  ["avg_systolic",    "systolic_bp"],
    "diastolic_bp": ["avg_diastolic",   "diastolic_bp"],
    "body_temp":    ["avg_temp",        "body_temp"],
    "spo2":         ["avg_spo2",        "spo2"],
}

RISK_FEATURE_NAMES: List[str] = [
    f"{vital}_{stat}"
    for vital in _SEQ_VITALS
    for stat in ("mean", "std", "min", "max", "slope", "mrv")
] + [
    "resting_high_hr_days",
    "low_spo2_days",
    "fever_days",
    "spo2_temp_danger_days",
    "critical_escalation",
    "activity_decline",
    "hr_activity_mismatch",
    "max_systolic_slope",
    "spo2_min_slope",
    "critical_ratio",
    "shock_index",
    "activity_adjusted_hr",
]


def _to_float(val) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, (int, float, np.number)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


# linear trend over the window, positive = going up
def _slope(values: Sequence[Optional[float]]) -> float:
    clean = [fv for v in values if (fv := _to_float(v)) is not None]
    n = len(clean)
    if n < 2:
        return 0.0
    y = np.asarray(clean, dtype=np.float64)
    x_centered = np.arange(n, dtype=np.float64) - 0.5 * (n - 1)
    denom = n * (n * n - 1.0) / 12.0
    if denom <= 0.0:
        return 0.0
    return float(np.dot(x_centered, y - y.mean()) / denom)


# mean reading variability - how jumpy the values are
def _compute_mrv(values: Sequence[Optional[float]]) -> float:
    clean = [fv for v in values if (fv := _to_float(v)) is not None]
    if len(clean) < 2:
        return 0.0
    arr = np.asarray(clean, dtype=np.float64)
    return float(np.mean(np.abs(np.diff(arr))))


def _rows_from_window(window) -> List[dict]:
    if window is None:
        return []
    if isinstance(window, list):
        return window
    # DataFrame or sequence of dict-like records
    if hasattr(window, "to_dict"):
        return window.to_dict("records")
    return list(window)


def _extract_series(rows: List[dict], candidates: Sequence[str],
                    default_fn=None) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for row in rows:
        found: Optional[float] = None
        for key in candidates:
            if key in row:
                fv = _to_float(row[key])
                if fv is not None:
                    found = fv
                    break
        if found is None and default_fn is not None:
            found = default_fn(row)
        out.append(found)
    return out


def _fallback_activity_ratio(row: dict) -> Optional[float]:
    for key in ("activity", "dominant_activity"):
        if key not in row or row[key] is None:
            continue
        raw = row[key]
        if isinstance(raw, str):
            s = raw.strip().lower()
            if s:
                return 1.0 if s == "active" else 0.0
            continue
        fv = _to_float(raw)
        if fv is not None:
            return 1.0 if fv >= 3.0 else 0.0
    return None


def _fallback_critical_count(row: dict) -> float:
    status = row.get("worst_status") or row.get("status")
    return 1.0 if status == "Critical" else 0.0


def engineer_features_from_window(window) -> Dict[str, float]:
    rows = _rows_from_window(window)
    features: Dict[str, float] = {}

    if not rows:
        for name in RISK_FEATURE_NAMES:
            features[name] = 0 if name.endswith("_days") else 0.0
        return features

    for vital in _SEQ_VITALS:
        vals = _extract_series(rows, _SEQ_COL_MAP[vital])
        clean = [v for v in vals if v is not None]
        if not clean:
            features[f"{vital}_mean"]  = 0.0
            features[f"{vital}_std"]   = 0.0
            features[f"{vital}_min"]   = 0.0
            features[f"{vital}_max"]   = 0.0
            features[f"{vital}_slope"] = 0.0
            features[f"{vital}_mrv"]   = 0.0
        else:
            arr = np.asarray(clean, dtype=np.float64)
            features[f"{vital}_mean"]  = float(np.mean(arr))
            features[f"{vital}_std"]   = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            features[f"{vital}_min"]   = float(np.min(arr))
            features[f"{vital}_max"]   = float(np.max(arr))
            features[f"{vital}_slope"] = _slope(clean)
            features[f"{vital}_mrv"]   = _compute_mrv(clean)

    max_hr    = _extract_series(rows, ["max_heart_rate", "heart_rate", "avg_heart_rate"])
    max_sys   = _extract_series(rows, ["max_systolic", "systolic_bp", "avg_systolic"])
    max_temp  = _extract_series(rows, ["max_temp", "body_temp", "avg_temp"])
    min_spo2  = _extract_series(rows, ["min_spo2", "spo2", "avg_spo2"])
    act_ratio = _extract_series(rows, ["activity_ratio"], default_fn=_fallback_activity_ratio)
    crit_cnt  = _extract_series(rows, ["critical_count"], default_fn=_fallback_critical_count)
    total_r   = _extract_series(rows, ["total_readings"], default_fn=lambda _r: 1.0)
    avg_conf  = _extract_series(rows, ["avg_confidence", "confidence"])

    features["resting_high_hr_days"] = int(sum(
        1 for hr, ar in zip(max_hr, act_ratio)
        if hr is not None and ar is not None and hr > 110.0 and ar < 0.3
    ))
    features["low_spo2_days"] = int(sum(
        1 for s in min_spo2 if s is not None and s < 93.0
    ))
    features["fever_days"] = int(sum(
        1 for t in max_temp if t is not None and t > 37.8
    ))
    features["spo2_temp_danger_days"] = int(sum(
        1 for s, t in zip(min_spo2, max_temp)
        if s is not None and t is not None and s < 93.0 and t > 37.8
    ))
    crit_rate = [
        (c / r) if (c is not None and r is not None and r > 0.0) else 0.0
        for c, r in zip(crit_cnt, total_r)
    ]
    features["critical_escalation"] = _slope(crit_rate)
    features["activity_decline"]    = _slope(act_ratio)

    mismatches = [
        hr * (1.0 - ar) for hr, ar in zip(max_hr, act_ratio)
        if hr is not None and ar is not None
    ]
    features["hr_activity_mismatch"] = (
        float(sum(mismatches) / len(mismatches)) if mismatches else 0.0
    )
    features["max_systolic_slope"] = _slope(max_sys)
    features["spo2_min_slope"]     = _slope(min_spo2)

    t_crit  = sum(c for c in crit_cnt if c is not None)
    t_total = sum(r for r in total_r if r is not None)
    features["critical_ratio"]   = float(t_crit / t_total) if t_total > 0.0 else 0.0
    features["confidence_trend"] = _slope(avg_conf)

    mean_hr  = features.get("heart_rate_mean", 0.0)
    mean_sys = features.get("systolic_bp_mean", 1.0)
    features["shock_index"] = float(mean_hr / max(mean_sys, 1.0))  # >1.0 is bad

    valid_act = [a for a in act_ratio if a is not None]
    mean_act = float(np.mean(valid_act)) if valid_act else 0.0
    features["activity_adjusted_hr"] = float(mean_hr / max(mean_act, 0.1))

    return features


def vectorize_window_features(features: dict) -> np.ndarray:
    vec = np.zeros(len(RISK_FEATURE_NAMES), dtype=np.float32)
    for i, name in enumerate(RISK_FEATURE_NAMES):
        fv = _to_float(features.get(name, 0.0))
        vec[i] = fv if fv is not None else 0.0
    return vec


def _summarize_patient_chunk(df) -> Dict[int, List[dict]]:
    """Aggregate raw sensor readings into daily summary dicts per patient."""
    import pandas as pd

    if df.empty:
        return {}

    df = df.copy()
    df["status"] = derive_severity_vectorized(df)
    df["_is_crit"] = (df["status"] == "Critical").astype(np.int32)
    df["_is_unh"]  = (df["status"] == "Unhealthy").astype(np.int32)

    act_num = pd.to_numeric(df["activity"], errors="coerce").fillna(0)
    df["_act_int"] = act_num.round().astype(np.int32)
    df["_is_active"] = (act_num >= 3).astype(np.float32)

    for col in ("heart_rate", "systolic_bp", "diastolic_bp", "body_temp", "spo2"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    grouped = df.groupby(["patient_id", "sim_date"], sort=True)

    agg_df = grouped.agg(
        avg_heart_rate=("heart_rate", "mean"),
        avg_systolic=("systolic_bp", "mean"),
        avg_diastolic=("diastolic_bp", "mean"),
        avg_temp=("body_temp", "mean"),
        avg_spo2=("spo2", "mean"),
        max_heart_rate=("heart_rate", "max"),
        max_systolic=("systolic_bp", "max"),
        max_temp=("body_temp", "max"),
        min_spo2=("spo2", "min"),
        activity_ratio=("_is_active", "mean"),
        critical_count=("_is_crit", "sum"),
        unhealthy_count=("_is_unh", "sum"),
        total_readings=("_is_crit", "count"),
    ).reset_index()

    # Vectorized dominant_activity without per-group Python Series allocations
    act_counts = (
        df.groupby(["patient_id", "sim_date", "_act_int"], sort=False)
        .size()
        .reset_index(name="_cnt")
        .sort_values(["patient_id", "sim_date", "_cnt"], ascending=[True, True, False])
        .drop_duplicates(["patient_id", "sim_date"])
        .rename(columns={"_act_int": "dominant_activity"})
    )
    agg_df = agg_df.merge(
        act_counts[["patient_id", "sim_date", "dominant_activity"]],
        on=["patient_id", "sim_date"],
        how="left",
    )
    agg_df["dominant_activity"] = agg_df["dominant_activity"].fillna(0).astype(np.int32)

    per_patient: Dict[int, List[dict]] = {}
    for row in agg_df.to_dict("records"):
        pid = int(row["patient_id"])
        crit_cnt = int(row["critical_count"])
        unh_cnt  = int(row["unhealthy_count"])
        if crit_cnt > 0:
            worst = "Critical"
        elif unh_cnt > 0:
            worst = "Unhealthy"
        else:
            worst = "Healthy"

        summary = {
            "patient_id":        pid,
            "sim_date":          str(row["sim_date"]),
            "avg_heart_rate":    _to_float(row["avg_heart_rate"]),
            "avg_systolic":      _to_float(row["avg_systolic"]),
            "avg_diastolic":     _to_float(row["avg_diastolic"]),
            "avg_temp":          _to_float(row["avg_temp"]),
            "avg_spo2":          _to_float(row["avg_spo2"]),
            "dominant_activity": int(row["dominant_activity"]),
            "max_heart_rate":    _to_float(row["max_heart_rate"]),
            "max_systolic":      _to_float(row["max_systolic"]),
            "max_temp":          _to_float(row["max_temp"]),
            "min_spo2":          _to_float(row["min_spo2"]),
            "activity_ratio":    _to_float(row["activity_ratio"]) or 0.0,
            "worst_status":      worst,
            "critical_count":    crit_cnt,
            "total_readings":    int(row["total_readings"]),
            "avg_confidence":    0.90,
        }
        per_patient.setdefault(pid, []).append(summary)

    return per_patient


def _fit_platt_calibration(
    logits: np.ndarray, labels: np.ndarray, init_bias: float = 0.0
) -> Tuple[float, float]:
    """Fit monotonic Platt scaling (scale > 0, bias) minimizing validation BCE."""
    if len(logits) < 10 or len(np.unique(labels)) < 2:
        return 1.0, 0.0

    logits_t = torch.tensor(logits, dtype=torch.float64)
    labels_t = torch.tensor(labels, dtype=torch.float64)
    log_scale = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    bias = torch.tensor([float(init_bias)], dtype=torch.float64, requires_grad=True)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.LBFGS([log_scale, bias], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def _closure():
        opt.zero_grad()
        scale = torch.exp(torch.clamp(log_scale, -4.0, 4.0))
        loss = loss_fn(logits_t * scale + bias, labels_t)
        loss.backward()
        return loss

    try:
        opt.step(_closure)
        scale_val = float(torch.exp(torch.clamp(log_scale.detach(), -4.0, 4.0)).item())
        bias_val = float(bias.detach().item())
        if math.isfinite(scale_val) and math.isfinite(bias_val) and scale_val > 0.0:
            return scale_val, bias_val
    except Exception:
        pass
    return 1.0, 0.0


class PredictionEngine:
    def __init__(self, checkpoint_path: Optional[str] = None):
        self.checkpoint_path = checkpoint_path or RISK_CHECKPOINT_PATH
        self._engine: TabNetEngine = get_engine()
        self.risk_model: Optional[TabNet] = None
        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None
        self.calib_scale: float = 1.0
        self.calib_bias: float = 0.0
        self.feature_names: List[str] = list(RISK_FEATURE_NAMES)
        self.metrics: dict = {}
        self._risk_ready: bool = False
        self._lock = threading.Lock()

        if os.path.exists(self.checkpoint_path):
            self._load_risk_model(self.checkpoint_path)

    def _load_risk_model(self, path: Optional[str] = None) -> bool:
        target = path or self.checkpoint_path
        try:
            checkpoint = torch.load(target, map_location=DEVICE, weights_only=True)
            input_dim  = int(checkpoint.get("input_dim", len(RISK_FEATURE_NAMES)))
            output_dim = int(checkpoint.get("output_dim", 2))
            n_d        = int(checkpoint.get("n_d", 32))
            n_a        = int(checkpoint.get("n_a", 32))
            n_steps    = int(checkpoint.get("n_steps", 4))
            ckpt_features = list(checkpoint.get("feature_names", []))

            mean_arr = np.asarray(
                checkpoint.get("scaler_mean", [0.0] * input_dim), dtype=np.float32
            )
            std_arr = np.asarray(
                checkpoint.get("scaler_std", [1.0] * input_dim), dtype=np.float32
            )
            if (
                input_dim != len(RISK_FEATURE_NAMES)
                or (ckpt_features and ckpt_features != RISK_FEATURE_NAMES)
                or mean_arr.shape != (input_dim,)
                or std_arr.shape != (input_dim,)
            ):
                raise ValueError(
                    f"Incompatible Stage-2 risk checkpoint schema "
                    f"(input_dim={input_dim}, expected {len(RISK_FEATURE_NAMES)})"
                )
            std_arr = np.where(std_arr < 1e-6, 1.0, std_arr).astype(np.float32)

            model = TabNet(
                input_dim=input_dim,
                output_dim=output_dim,
                n_d=n_d,
                n_a=n_a,
                n_steps=n_steps,
                gamma=1.5,
                virtual_batch_size=128,
            ).to(DEVICE)
            state_dict = {
                k: v for k, v in checkpoint["model_state_dict"].items()
                if not k.startswith("initial_embedding.")
            }
            model.load_state_dict(state_dict)
            model.eval()

            with torch.no_grad():
                _dummy = torch.zeros(1, input_dim, dtype=torch.float32, device=DEVICE)
                model(_dummy, return_attention=True)

            calib_scale = float(checkpoint.get("calib_scale", 1.0))
            calib_bias = float(checkpoint.get("calib_bias", 0.0))
            if not math.isfinite(calib_scale) or calib_scale <= 0.0:
                calib_scale = 1.0
            if not math.isfinite(calib_bias):
                calib_bias = 0.0

            with self._lock:
                self.risk_model    = model
                self.scaler_mean   = mean_arr
                self.scaler_std    = std_arr
                self.calib_scale   = calib_scale
                self.calib_bias    = calib_bias
                self.feature_names = ckpt_features or list(RISK_FEATURE_NAMES)
                self.metrics       = dict(checkpoint.get("metrics", {}))
                self._risk_ready   = True
            return True
        except Exception as e:
            print(f"[WARN] Failed to load Stage-2 risk model from {target}: {e}")
            with self._lock:
                self.risk_model  = None
                self._risk_ready = False
            return False

    @property
    def is_risk_model_ready(self) -> bool:
        return bool(self._risk_ready and self.risk_model is not None)

    @property
    def is_ready(self) -> bool:
        return self.is_risk_model_ready or self._engine.is_ready

    def run_prediction_with_rows(
        self, patient_id, window_rows: List[dict], sim_date=None
    ) -> Optional[dict]:
        if not window_rows or len(window_rows) < WINDOW_DAYS:
            return None

        window = window_rows[-WINDOW_DAYS:]

        if self.is_risk_model_ready:
            feats = engineer_features_from_window(window)
            vec   = vectorize_window_features(feats)
            x_std = np.clip(
                (vec - self.scaler_mean) / self.scaler_std, -10.0, 10.0
            ).astype(np.float32)
            x_tensor = torch.tensor(x_std, dtype=torch.float32, device=DEVICE).unsqueeze(0)

            with self._lock:
                self.risk_model.eval()
                with torch.no_grad():
                    _, risk_logits, attention = self.risk_model(
                        x_tensor, return_attention=True
                    )
                    cal_logits = risk_logits.squeeze() * self.calib_scale + self.calib_bias
                    risk_prob = float(torch.sigmoid(cal_logits).item())

            if attention is not None:
                att_np = attention.squeeze(0).detach().cpu().numpy()
                top_idx = np.argsort(att_np)[-3:][::-1]
                top_factors = [self.feature_names[int(i)] for i in top_idx]
            else:
                top_factors = self.feature_names[:3]

            low_conf = risk_prob < RISK_CONFIDENCE_THRESHOLD
            result = {
                "risk_label":     "HIGH RISK" if risk_prob >= RISK_LABEL_THRESHOLD else "LOW RISK",
                "risk_score":     round(risk_prob, 4),
                "model":          "Hearth 7-Day Risk TabNet",
                "top_factors":    top_factors,
                "window_days":    len(window),
                "lookahead_days": LOOKAHEAD_DAYS,
                "low_confidence": low_conf,
            }
            if low_conf:
                result["note"] = (
                    f"Risk score ({risk_prob:.2f}) is below the confidence threshold "
                    f"({RISK_CONFIDENCE_THRESHOLD}). Treat as indicative only."
                )
            return result

        # Fallback to Stage-1 model when Stage-2 checkpoint is not yet trained
        result = self._engine.predict_risk(str(patient_id), window)
        if result is None:
            return None
        result["model"] = "Hearth Model (Stage-1 Fallback)"
        result.setdefault("window_days", len(window))
        result.setdefault("lookahead_days", LOOKAHEAD_DAYS)

        risk_score = result.get("risk_score", 1.0)
        if risk_score < RISK_CONFIDENCE_THRESHOLD:
            result["low_confidence"] = True
            result["note"] = (
                f"Risk score ({risk_score:.2f}) is below the confidence threshold "
                f"({RISK_CONFIDENCE_THRESHOLD}). Treat as indicative only."
            )
        else:
            result["low_confidence"] = False
        return result

    def _format_stage2_result(self, risk_prob: float, att_np: Optional[np.ndarray], window_len: int) -> dict:
        if att_np is not None:
            top_idx = np.argsort(att_np)[-3:][::-1]
            top_factors = [self.feature_names[int(i)] for i in top_idx]
        else:
            top_factors = self.feature_names[:3]

        low_conf = risk_prob < RISK_CONFIDENCE_THRESHOLD
        result = {
            "risk_label":     "HIGH RISK" if risk_prob >= RISK_LABEL_THRESHOLD else "LOW RISK",
            "risk_score":     round(risk_prob, 4),
            "model":          "Hearth 7-Day Risk TabNet",
            "top_factors":    top_factors,
            "window_days":    window_len,
            "lookahead_days": LOOKAHEAD_DAYS,
            "low_confidence": low_conf,
        }
        if low_conf:
            result["note"] = (
                f"Risk score ({risk_prob:.2f}) is below the confidence threshold "
                f"({RISK_CONFIDENCE_THRESHOLD}). Treat as indicative only."
            )
        return result

    def run_predictions_batch(
        self, patient_windows: Sequence[Tuple[int, List[dict]]]
    ) -> Dict[int, dict]:
        """Run risk prediction for multiple patients in a single batched forward pass."""
        eligible = [
            (int(pid), rows[-WINDOW_DAYS:])
            for pid, rows in patient_windows
            if rows and len(rows) >= WINDOW_DAYS
        ]
        if not eligible:
            return {}

        if self.is_risk_model_ready:
            vecs = np.stack(
                [vectorize_window_features(engineer_features_from_window(w)) for _, w in eligible],
                axis=0,
            )
            with self._lock:
                if not self.is_risk_model_ready:
                    return {
                        pid: res
                        for pid, w in eligible
                        if (res := self.run_prediction_with_rows(pid, w)) is not None
                    }
                x_std = np.clip((vecs - self.scaler_mean) / self.scaler_std, -10.0, 10.0).astype(np.float32)
                x_tensor = torch.from_numpy(x_std).to(DEVICE)
                self.risk_model.eval()
                with torch.no_grad():
                    _, risk_logits, attention = self.risk_model(x_tensor, return_attention=True)
                    cal_logits = risk_logits.squeeze(-1) * self.calib_scale + self.calib_bias
                    probs = torch.sigmoid(cal_logits).detach().cpu().numpy()
                    att_batch = attention.detach().cpu().numpy() if attention is not None else None

            probs = np.atleast_1d(probs)
            results: Dict[int, dict] = {}
            for i, (pid, w) in enumerate(eligible):
                att_i = att_batch[i] if att_batch is not None else None
                results[pid] = self._format_stage2_result(float(probs[i]), att_i, len(w))
            return results

        results = {}
        for pid, w in eligible:
            res = self.run_prediction_with_rows(pid, w)
            if res is not None:
                results[pid] = res
        return results

    def _build_training_windows(
        self, db_path: str, max_patients: Optional[int]
    ) -> Tuple[List[np.ndarray], List[float], List[int], int]:
        import pandas as pd
        from data import logger as data_logger

        patient_ids, chunk_iter = data_logger.iter_sensor_patient_chunks(
            db_path=db_path, chunk_size=25, max_patients=max_patients
        )
        if not patient_ids:
            return [], [], [], 0

        cols = [
            "patient_id", "sim_date", "heart_rate", "systolic_bp",
            "diastolic_bp", "body_temp", "spo2", "activity",
        ]
        X_list: List[np.ndarray] = []
        y_list: List[float] = []
        groups_list: List[int] = []
        total_days = 0

        for rows in chunk_iter:
            df_chunk = pd.DataFrame(rows, columns=cols)
            if df_chunk.empty:
                continue
            per_patient_days = _summarize_patient_chunk(df_chunk)
            for pid, days in per_patient_days.items():
                days.sort(key=lambda d: d["sim_date"])
                total_days += len(days)
                if len(days) < WINDOW_DAYS + LOOKAHEAD_DAYS:
                    continue

                parsed_dates = [
                    datetime.strptime(d["sim_date"], "%Y-%m-%d").date()
                    for d in days
                ]
                for i in range(WINDOW_DAYS - 1, len(days) - LOOKAHEAD_DAYS):
                    window_days = days[i - WINDOW_DAYS + 1 : i + 1]
                    vec = vectorize_window_features(engineer_features_from_window(window_days))

                    anchor_date = parsed_dates[i]
                    label = 0.0
                    for j in range(i + 1, i + 1 + LOOKAHEAD_DAYS):
                        delta = (parsed_dates[j] - anchor_date).days
                        if 0 < delta <= LOOKAHEAD_DAYS and days[j]["critical_count"] >= DEBOUNCE_THRESHOLD:
                            label = 1.0
                            break

                    X_list.append(vec)
                    y_list.append(label)
                    groups_list.append(pid)

        return X_list, y_list, groups_list, total_days

    def train_from_db(
        self,
        epochs: int = RISK_MODEL_EPOCHS,
        batch_size: int = RISK_MODEL_BATCH_SIZE,
        lr: float = RISK_MODEL_LR,
        max_patients: Optional[int] = None,
        output_path: Optional[str] = None,
        sensor_db_path: Optional[str] = None,
    ) -> Optional[dict]:
        from sklearn.metrics import (
            average_precision_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from sklearn.model_selection import GroupShuffleSplit
        from data import logger as data_logger

        db_path   = sensor_db_path or data_logger.SENSOR_DB_PATH
        save_path = output_path or self.checkpoint_path

        print("\n" + "=" * 62)
        print("  HEARTH AI — Stage-2 7-Day Risk TabNet Training")
        print("=" * 62)
        print(f"  Device:      {DEVICE}")
        print(f"  Sensor DB:   {db_path}")
        print(f"  Output Path: {save_path}")
        print(f"  Window:      {WINDOW_DAYS} days → Lookahead: {LOOKAHEAD_DAYS} days")
        print(f"  Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr}")

        if not os.path.exists(db_path):
            print(f"[ERROR] Sensor database not found: {db_path}")
            return None

        print("\n[1/4] Building daily summaries & sliding windows from sensor_data...")
        X_list, y_list, groups_list, total_days = self._build_training_windows(
            db_path, max_patients
        )
        if not X_list:
            print(
                f"[ERROR] No {WINDOW_DAYS}-day windows with {LOOKAHEAD_DAYS}-day "
                f"lookahead could be constructed (need ≥ {WINDOW_DAYS + LOOKAHEAD_DAYS} days/patient)."
            )
            return None

        X      = np.vstack(X_list).astype(np.float32)
        y      = np.asarray(y_list, dtype=np.float32)
        groups = np.asarray(groups_list, dtype=np.int64)

        n_samples = len(y)
        n_pos_all = int((y == 1.0).sum())
        pos_rate  = n_pos_all / max(1, n_samples)
        unique_patients = np.unique(groups)
        print(
            f"       Patients: {len(unique_patients):,} | Daily summaries: {total_days:,} | "
            f"Windows: {n_samples:,} × {X.shape[1]} features"
        )
        print(
            f"       Positive (Critical in next {LOOKAHEAD_DAYS}d): "
            f"{n_pos_all:,} / {n_samples:,} ({pos_rate * 100:.2f}%)"
        )

        print("\n[2/4] Splitting by patient group & fitting z-score scaler...")
        if len(unique_patients) >= 2:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            train_idx, val_idx = next(gss.split(X, y, groups=groups))
        else:
            split_at = max(1, int(0.8 * n_samples))
            train_idx = np.arange(split_at)
            val_idx   = np.arange(split_at, n_samples) if split_at < n_samples else np.arange(n_samples)

        X_train, y_train = X[train_idx], y[train_idx]
        X_val,   y_val   = X[val_idx],   y[val_idx]

        scaler_mean = np.mean(X_train, axis=0).astype(np.float32)
        scaler_std  = np.std(X_train, axis=0).astype(np.float32)
        scaler_std  = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)

        X_train_scaled = np.clip((X_train - scaler_mean) / scaler_std, -10.0, 10.0).astype(np.float32)
        X_val_scaled   = np.clip((X_val   - scaler_mean) / scaler_std, -10.0, 10.0).astype(np.float32)

        n_pos = int((y_train == 1.0).sum())
        n_neg = int((y_train == 0.0).sum())
        pos_weight_val = min(10.0, max(1.0, n_neg / max(1, n_pos)))
        print(
            f"       Train windows: {len(y_train):,} (pos={n_pos:,}) | "
            f"Val windows: {len(y_val):,} (pos={int((y_val == 1.0).sum()):,})"
        )
        print(f"       BCE pos_weight: {pos_weight_val:.2f}")

        _pin = DEVICE.type == "cuda"
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train_scaled, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32),
            ),
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(X_train_scaled) > batch_size,
            pin_memory=_pin,
            num_workers=0,
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_val_scaled, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32),
            ),
            batch_size=batch_size,
            shuffle=False,
            pin_memory=_pin,
            num_workers=0,
        )

        print("\n[3/4] Initializing Stage-2 Risk TabNet...")
        vbatch = 128
        model = TabNet(
            input_dim=len(RISK_FEATURE_NAMES),
            output_dim=0,
            n_d=32,
            n_a=32,
            n_steps=4,
            gamma=1.5,
            virtual_batch_size=vbatch,
        ).to(DEVICE)

        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=DEVICE)
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=RISK_MODEL_WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=4
        )

        save_dir = os.path.dirname(os.path.abspath(save_path))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        print("\n[4/4] Training Stage-2 Risk TabNet...")
        best_pr_auc = -1.0
        best_metrics: dict = {}

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            n_batches = 0

            for batch_x, batch_y in train_loader:
                if batch_x.size(0) < 2:
                    continue
                # Avoid a size-1 trailing chunk inside GhostBatchNorm
                if batch_x.size(0) > vbatch and (batch_x.size(0) % vbatch) == 1:
                    batch_x = batch_x[:-1]
                    batch_y = batch_y[:-1]

                batch_x = batch_x.to(DEVICE)
                batch_y = batch_y.to(DEVICE)
                optimizer.zero_grad()
                _, risk_logits, _ = model(batch_x)
                loss = criterion(risk_logits.squeeze(-1), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                n_batches += 1

            avg_loss = total_loss / max(1, n_batches)

            model.eval()
            val_probs_list: List[np.ndarray] = []
            val_labels_list: List[np.ndarray] = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    _, risk_logits, _ = model(batch_x.to(DEVICE))
                    probs = torch.sigmoid(risk_logits.squeeze(-1)).cpu().numpy()
                    val_probs_list.append(np.atleast_1d(probs))
                    val_labels_list.append(batch_y.numpy())

            val_probs  = np.concatenate(val_probs_list)
            val_labels = np.concatenate(val_labels_list)

            has_both_classes = len(np.unique(val_labels)) > 1
            pr_auc = (
                float(average_precision_score(val_labels, val_probs))
                if has_both_classes else 0.0
            )
            roc_auc = (
                float(roc_auc_score(val_labels, val_probs))
                if has_both_classes else 0.0
            )

            if pr_auc > best_pr_auc:
                best_pr_auc = pr_auc
                best_metrics = {
                    "val_pr_auc":  round(pr_auc, 4),
                    "val_roc_auc": round(roc_auc, 4),
                    "best_epoch":  epoch + 1,
                    "pos_rate":    round(pos_rate, 4),
                    "train_windows": int(len(y_train)),
                    "val_windows":   int(len(y_val)),
                }
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "input_dim":        len(RISK_FEATURE_NAMES),
                    "output_dim":       0,
                    "n_d":              32,
                    "n_a":              32,
                    "n_steps":          4,
                    "feature_names":    list(RISK_FEATURE_NAMES),
                    "scaler_mean":      [float(v) for v in scaler_mean],
                    "scaler_std":       [float(v) for v in scaler_std],
                    "window_days":      WINDOW_DAYS,
                    "lookahead_days":   LOOKAHEAD_DAYS,
                    "metrics":          best_metrics,
                }
                torch.save(checkpoint, save_path)

            scheduler.step(pr_auc)

            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
                print(
                    f"       Epoch {epoch + 1:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                    f"Val PR-AUC: {pr_auc:.4f} | Val ROC-AUC: {roc_auc:.4f}"
                )

        # Reload best checkpoint, fit Platt calibration on validation logits, and evaluate
        self.checkpoint_path = save_path
        if not self._load_risk_model(save_path) or self.risk_model is None:
            print("[ERROR] Stage-2 checkpoint could not be loaded for evaluation.")
            return None

        eval_logits_list: List[np.ndarray] = []
        eval_labels_list: List[np.ndarray] = []
        att_sum = np.zeros(len(RISK_FEATURE_NAMES), dtype=np.float64)
        att_count = 0

        self.risk_model.eval()
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                _, risk_logits, att_batch = self.risk_model(
                    batch_x.to(DEVICE), return_attention=True
                )
                logits_np = risk_logits.squeeze(-1).cpu().numpy()
                eval_logits_list.append(np.atleast_1d(logits_np))
                eval_labels_list.append(batch_y.numpy())
                if att_batch is not None:
                    att_sum += att_batch.cpu().numpy().sum(axis=0)
                    att_count += att_batch.shape[0]

        eval_logits = np.concatenate(eval_logits_list).astype(np.float64)
        eval_labels = np.concatenate(eval_labels_list).astype(np.int64)

        init_bias = -math.log(max(1.0, pos_weight_val))
        calib_scale, calib_bias = _fit_platt_calibration(
            eval_logits, eval_labels.astype(np.float64), init_bias=init_bias
        )
        with self._lock:
            self.calib_scale = calib_scale
            self.calib_bias = calib_bias

        cal_logits = np.clip(eval_logits * calib_scale + calib_bias, -50.0, 50.0)
        eval_probs = 1.0 / (1.0 + np.exp(-cal_logits))
        eval_preds = (eval_probs >= RISK_LABEL_THRESHOLD).astype(np.int64)

        has_both = len(np.unique(eval_labels)) > 1
        final_roc = float(roc_auc_score(eval_labels, eval_probs)) if has_both else 0.0
        final_pr  = float(average_precision_score(eval_labels, eval_probs)) if has_both else 0.0
        prec = float(precision_score(eval_labels, eval_preds, zero_division=0))
        rec  = float(recall_score(eval_labels, eval_preds, zero_division=0))
        f1   = float(f1_score(eval_labels, eval_preds, zero_division=0))
        brier = float(np.mean((eval_probs - eval_labels) ** 2))
        val_pos_rate = float(eval_labels.mean())
        mean_pred_prob = float(eval_probs.mean())
        cm   = confusion_matrix(eval_labels, eval_preds, labels=[0, 1])

        avg_att = (
            att_sum / att_count
            if att_count > 0
            else np.ones(len(RISK_FEATURE_NAMES), dtype=np.float64) / len(RISK_FEATURE_NAMES)
        )
        top_att = sorted(
            zip(RISK_FEATURE_NAMES, avg_att), key=lambda x: x[1], reverse=True
        )

        final_metrics = {
            **best_metrics,
            "val_roc_auc":    round(final_roc, 4),
            "val_pr_auc":     round(final_pr, 4),
            "precision":      round(prec, 4),
            "recall":         round(rec, 4),
            "f1":             round(f1, 4),
            "brier_score":    round(brier, 4),
            "val_pos_rate":   round(val_pos_rate, 4),
            "mean_pred_prob": round(mean_pred_prob, 4),
            "calib_scale":    round(calib_scale, 4),
            "calib_bias":     round(calib_bias, 4),
            "threshold":      RISK_LABEL_THRESHOLD,
        }
        self.metrics = final_metrics

        # Persist fitted calibration parameters & final metrics into the best checkpoint
        saved_ckpt = torch.load(save_path, map_location="cpu", weights_only=True)
        saved_ckpt["calib_scale"] = float(calib_scale)
        saved_ckpt["calib_bias"]  = float(calib_bias)
        saved_ckpt["metrics"]     = final_metrics
        torch.save(saved_ckpt, save_path)

        print("\n" + "=" * 62)
        print("  HEARTH AI — Stage-2 Risk TabNet Post-Training Evaluation")
        print("=" * 62)
        print(f"  ROC-AUC:     {final_roc:.4f}")
        print(f"  PR-AUC:      {final_pr:.4f}")
        print(f"  Calibration: scale={calib_scale:.4f}, bias={calib_bias:+.4f} | Brier={brier:.4f}")
        print(f"  Prob Mean:   {mean_pred_prob:.4f} (actual val pos rate: {val_pos_rate:.4f})")
        print(f"  Threshold:   {RISK_LABEL_THRESHOLD:.2f}")
        print(f"  Precision:   {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print("\n  [Confusion Matrix  (rows=Actual, cols=Pred)]")
        print(f"               Pred LOW   Pred HIGH")
        print(f"    Actual LOW  {cm[0, 0]:>8,}   {cm[0, 1]:>9,}")
        print(f"    Actual HIGH {cm[1, 0]:>8,}   {cm[1, 1]:>9,}")
        print("\n  [Top 10 Attention Features]")
        print(f"  {'Feature':<26} {'Attention':>10}")
        print(f"  {'-' * 38}")
        for fname, fval in top_att[:10]:
            print(f"  {fname:<26} {fval:>10.4f}")
        print("=" * 62)
        print(f"  Saved Stage-2 checkpoint → {save_path}")
        print("=" * 62)

        return final_metrics

    def train(self, max_samples: Optional[int] = None, **kwargs):
        if max_samples is not None:
            print("[WARN] PredictionEngine.train(max_samples=...) is deprecated; use max_patients instead.")
        return self.train_from_db(**kwargs)


_predictor_instance: Optional[PredictionEngine] = None
_predictor_lock = threading.Lock()


def get_predictor() -> PredictionEngine:
    global _predictor_instance
    if _predictor_instance is None:
        with _predictor_lock:
            if _predictor_instance is None:
                _predictor_instance = PredictionEngine()
    return _predictor_instance


if __name__ == "__main__":
    import argparse

    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Train the Stage-2 7-Day Risk TabNet predictor."
    )
    parser.add_argument("--epochs", type=int, default=RISK_MODEL_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=RISK_MODEL_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=RISK_MODEL_LR)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="(Deprecated) ignored; use --max-patients")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--sensor-db", type=str, default=None)
    args = parser.parse_args()

    if args.max_samples is not None:
        print("[WARN] --max-samples is deprecated for Stage-2 training; use --max-patients instead.")

    PredictionEngine(checkpoint_path=args.output).train_from_db(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_patients=args.max_patients,
        output_path=args.output,
        sensor_db_path=args.sensor_db,
    )
    print("[OK] Stage-2 risk predictor training complete.")
