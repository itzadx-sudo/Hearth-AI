from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import sys
from paths import _path
from config import (EXERTION_BIAS_HR, EXERTION_BIAS_SBP, RING_BUFFER_SIZE,
                    DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE, DEFAULT_LR,
                    DEFAULT_WEIGHT_DECAY, RISK_LABEL_THRESHOLD,
                    LOW_CONFIDENCE_THRESHOLD, LOOKAHEAD_DAYS, WINDOW_DAYS)
from constants import (VITALS, N_VITALS, FEATURE_NAMES, N_FEATURES, VITAL_BOUNDS,
                       LABEL_TO_IDX, IDX_TO_LABEL, NUM_CLASSES, CLINICAL_MEDIANS,
                       news2_score, classify_severity, coerce_activity)
from .layers import (FocalLoss, GhostBatchNorm, GLUBlock,
                     AttentiveTransformer, FeatureTransformer, TabNet)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()

_DEVICE_LABEL: dict = {
    "mps":  "GPU (unified memory)",
    "cuda": f"NVIDIA CUDA — {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU'}",
    "cpu":  "CPU (no GPU available)",
}
print(f"[ENGINE] Compute device: {_DEVICE_LABEL.get(DEVICE.type, DEVICE.type)}")

CHECKPOINT_PATH = _path("hearth_tabnet.pth")


def normalize_vitals_tanaka(reading: dict) -> dict:
    act = reading.get("activity")
    if isinstance(act, str):
        is_active = act.strip().lower() == "active"
        intensity_scale = 1.0
    else:
        is_active = isinstance(act, (int, float)) and act >= 3
        intensity_scale = 0.7 + (act - 3) * 0.20 if is_active else 0.0
    if not is_active:
        return reading
    normalized = reading.copy()
    hr  = reading.get("heart_rate")
    sbp = reading.get("systolic_bp")
    if hr  is not None and not math.isnan(hr):
        normalized["heart_rate"]  = max(25.0, hr  - EXERTION_BIAS_HR  * intensity_scale)
    if sbp is not None and not math.isnan(sbp):
        normalized["systolic_bp"] = max(50.0, sbp - EXERTION_BIAS_SBP * intensity_scale)
    return normalized



class DeviceRingBuffer:

    N_BASE_FEATURES = N_VITALS + 1
    IDX_HR   = 0
    IDX_SPO2 = 4

    def __init__(self, buffer_size: int = RING_BUFFER_SIZE, max_patients: int = 10_000):
        self.buffer_size = buffer_size
        self.max_patients = max_patients
        self._buffers: "OrderedDict[str, Tuple[np.ndarray, int]]" = OrderedDict()
        self._lock = threading.Lock()
        fallback_values = [
            _normalize(CLINICAL_MEDIANS[k], k) if k in VITAL_BOUNDS
            else (float(CLINICAL_MEDIANS.get(k, 0.0)) / 5.0 if k == "activity"
                  else float(CLINICAL_MEDIANS.get(k, 0.0)))
            for k in ["heart_rate", "systolic_bp", "diastolic_bp", "body_temp", "spo2", "activity"]
        ]
        self._fallback_np = np.asarray(fallback_values, dtype=np.float32)

    def _get_or_create_buffer(self, patient_id: str) -> Tuple[np.ndarray, int]:
        if patient_id in self._buffers:
            self._buffers.move_to_end(patient_id)
            return self._buffers[patient_id]
        if len(self._buffers) >= self.max_patients:
            self._buffers.popitem(last=False)
        buf = np.full((self.buffer_size, self.N_BASE_FEATURES), np.nan, dtype=np.float32)
        self._buffers[patient_id] = (buf, 0)
        return buf, 0

    def _push_and_impute_np(self, patient_id: str, base_row: np.ndarray) -> np.ndarray:
        buf, pos = self._get_or_create_buffer(patient_id)
        buf[pos] = base_row
        self._buffers[patient_id] = (buf, (pos + 1) % self.buffer_size)

        med = self._fallback_np.copy()
        valid_cols = ~np.isnan(buf).all(axis=0)
        if valid_cols.any():
            med[valid_cols] = np.nanmedian(buf[:, valid_cols], axis=0)

        imputed_base = np.where(np.isnan(base_row), med, base_row)
        # delta features: deviation from patient's recent baseline, scaled to match training
        # VITAL_BOUNDS HR range 200 / 50.0 = 4.0; SpO2 range 50 / 10.0 = 5.0
        delta_hr   = (imputed_base[self.IDX_HR]   - med[self.IDX_HR])   * 4.0
        delta_spo2 = (imputed_base[self.IDX_SPO2] - med[self.IDX_SPO2]) * 5.0

        out = np.empty(N_FEATURES, dtype=np.float32)
        out[:self.N_BASE_FEATURES] = imputed_base
        out[self.N_BASE_FEATURES]     = delta_hr
        out[self.N_BASE_FEATURES + 1] = delta_spo2
        return out

    def push_and_impute(self, patient_id: str, reading: torch.Tensor) -> torch.Tensor:
        if isinstance(reading, torch.Tensor):
            base_row = reading[:self.N_BASE_FEATURES].detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            base_row = np.asarray(reading[:self.N_BASE_FEATURES], dtype=np.float32)
        with self._lock:
            out = self._push_and_impute_np(patient_id, base_row)
        return torch.from_numpy(out).to(DEVICE)

    def batch_impute(self, patient_id: str, readings: torch.Tensor) -> torch.Tensor:
        if isinstance(readings, torch.Tensor):
            arr = readings[:, :self.N_BASE_FEATURES].detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            arr = np.asarray(readings, dtype=np.float32)[:, :self.N_BASE_FEATURES]
        out = np.empty((arr.shape[0], N_FEATURES), dtype=np.float32)
        with self._lock:
            for i in range(arr.shape[0]):
                out[i] = self._push_and_impute_np(patient_id, arr[i])
        return torch.from_numpy(out).to(DEVICE)

    def impute_patients_batch(
        self,
        patient_reading_indices: Dict[str, List[int]],
        X_np: np.ndarray,
    ) -> torch.Tensor:
        n = X_np.shape[0]
        out = np.empty((n, N_FEATURES), dtype=np.float32)
        with self._lock:
            for pid, idxs in patient_reading_indices.items():
                for global_i in idxs:
                    out[global_i] = self._push_and_impute_np(pid, X_np[global_i])
        return torch.from_numpy(out).to(DEVICE)



def derive_severity(reading: dict) -> str:
    def _f(key):
        v = reading.get(key)
        if v is None:
            return None
        try:
            fv = float(v)
            return None if math.isnan(fv) else fv
        except (TypeError, ValueError):
            return None

    hr_v   = _f("heart_rate")
    sbp_v  = _f("systolic_bp")
    temp_v = _f("body_temp")
    spo2_v = _f("spo2")
    hr   = hr_v   if hr_v   is not None else CLINICAL_MEDIANS["heart_rate"]
    sbp  = sbp_v  if sbp_v  is not None else CLINICAL_MEDIANS["systolic_bp"]
    temp = temp_v if temp_v is not None else CLINICAL_MEDIANS["body_temp"]
    spo2 = spo2_v if spo2_v is not None else CLINICAL_MEDIANS["spo2"]
    is_active = coerce_activity(reading.get("activity", 0)) >= 3

    return classify_severity(
        hr, sbp, temp, spo2,
        is_active=is_active,
        exertion_bias_hr=EXERTION_BIAS_HR,
        exertion_bias_sbp=EXERTION_BIAS_SBP,
    )


def derive_severity_vectorized(df) -> "pd.Series":
    def _col(name):
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").fillna(CLINICAL_MEDIANS.get(name, 0.0)).to_numpy(dtype=np.float64)
        return np.full(len(df), CLINICAL_MEDIANS.get(name, 0.0), dtype=np.float64)

    hr   = _col("heart_rate")
    sbp  = _col("systolic_bp")
    temp = _col("body_temp")
    spo2 = _col("spo2")

    act_raw = df["activity"] if "activity" in df.columns else pd.Series(0, index=df.index)
    act_numeric = pd.to_numeric(act_raw, errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    act_str = act_raw.astype(str).str.strip().str.lower().to_numpy()
    is_active = (act_numeric >= 3) | (act_str == "active") | (act_str == "walking") | (act_str == "vigorous") | (act_str == "intense")

    eff_hr  = np.where(is_active, np.maximum(hr  - EXERTION_BIAS_HR,  25.0), hr)
    eff_sbp = np.where(is_active, np.maximum(sbp - EXERTION_BIAS_SBP, 50.0), sbp)

    s_hr = np.where(
        (eff_hr <= 40.0) | (eff_hr > 130.0), 3,
        np.where(eff_hr > 110.0, 2,
                 np.where((eff_hr <= 50.0) | (eff_hr > 90.0), 1, 0))
    )
    s_sbp = np.where(
        (eff_sbp <= 90.0) | (eff_sbp >= 220.0), 3,
        np.where(eff_sbp <= 100.0, 2,
                 np.where(eff_sbp <= 110.0, 1, 0))
    )
    s_spo2 = np.where(
        spo2 <= 91.0, 3,
        np.where(spo2 <= 93.0, 2,
                 np.where(spo2 <= 95.0, 1, 0))
    )
    s_temp = np.where(
        temp <= 35.0, 3,
        np.where(temp > 39.0, 2,
                 np.where((temp <= 36.0) | (temp > 38.0), 1, 0))
    )

    total = s_hr + s_sbp + s_spo2 + s_temp
    max_single = np.maximum.reduce([s_hr, s_sbp, s_spo2, s_temp])

    base_label = np.where(
        (total >= 5) | (max_single >= 3), "Critical",
        np.where(total >= 2, "Unhealthy", "Healthy")
    )
    # tachycardia + hypotension: escalate when NEWS2 already flags Unhealthy (total >= 2)
    geri_critical = (base_label == "Unhealthy") & (eff_hr > 90.0) & (eff_sbp < 110.0)
    return pd.Series(np.where(geri_critical, "Critical", base_label), index=df.index)


# min-max scale to [0, 1] using clinical bounds
def _normalize(value: float, vital: str) -> float:
    lo, hi = VITAL_BOUNDS[vital]
    return float(np.clip((value - lo) / (hi - lo + 1e-8), 0.0, 1.0))


def reading_to_vec(reading: dict) -> np.ndarray:
    vec = []
    for v in VITALS:
        val = reading.get(v)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            vec.append(float("nan"))
        else:
            try:
                vec.append(_normalize(float(val), v))
            except (TypeError, ValueError):
                vec.append(float("nan"))
    vec.append(coerce_activity(reading.get("activity", 0)) / 5.0)
    return np.array(vec, dtype=np.float32)


def readings_to_base_matrix(readings: List[dict]) -> np.ndarray:
    n = len(readings)
    X_np = np.full((n, DeviceRingBuffer.N_BASE_FEATURES), np.nan, dtype=np.float32)
    for i, r in enumerate(readings):
        for j, vital in enumerate(VITALS):
            val = r.get(vital)
            if val is not None:
                try:
                    fval = float(val)
                    if not math.isnan(fval):
                        lo, hi = VITAL_BOUNDS[vital]
                        X_np[i, j] = max(0.0, min(1.0, (fval - lo) / (hi - lo + 1e-8)))
                except (TypeError, ValueError):
                    pass
        X_np[i, N_VITALS] = coerce_activity(r.get("activity", 0)) / 5.0
    return X_np


def reading_to_tensor(reading: dict, device: torch.device = DEVICE) -> torch.Tensor:
    return torch.tensor(reading_to_vec(reading), dtype=torch.float32, device=device)


class TabNetEngine:
    def __init__(self, checkpoint_path: Optional[str] = None):
        self.checkpoint_path = checkpoint_path or CHECKPOINT_PATH
        self.model: Optional[TabNet] = None
        self.is_ready = False
        self._lock = threading.Lock()
        self.ring_buffer = DeviceRingBuffer()
        if os.path.exists(self.checkpoint_path):
            self._load()

    def _load(self):
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=DEVICE, weights_only=True)
            input_dim = int(checkpoint.get("input_dim", N_FEATURES))
            output_dim = int(checkpoint.get("output_dim", NUM_CLASSES))
            if input_dim != N_FEATURES or output_dim != NUM_CLASSES:
                raise ValueError(
                    f"Incompatible Stage-1 checkpoint shape "
                    f"(input_dim={input_dim}, output_dim={output_dim}; "
                    f"expected {N_FEATURES}, {NUM_CLASSES})"
                )
            model = TabNet(
                input_dim  = input_dim,
                output_dim = output_dim,
                n_d        = int(checkpoint.get("n_d", 32)),
                n_a        = int(checkpoint.get("n_a", 32)),
                n_steps    = int(checkpoint.get("n_steps", 5)),
            ).to(DEVICE)
            state_dict = {
                k: v for k, v in checkpoint["model_state_dict"].items()
                if not k.startswith("initial_embedding.")
            }
            model.load_state_dict(state_dict)
            model.eval()

            with torch.no_grad():
                _dummy = torch.zeros(1, N_FEATURES, device=DEVICE)
                model(_dummy)

            self.model = model
            self.is_ready = True
        except Exception as e:
            print(f"[WARN] Failed to load model: {e}")
            self.model = None
            self.is_ready = False

    def _save(self, config: dict = None):
        if self.model is None:
            return
        parent_dir = os.path.dirname(self.checkpoint_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "input_dim": N_FEATURES, "output_dim": NUM_CLASSES,
            "n_d": self.model.n_d, "n_a": self.model.n_a, "n_steps": self.model.n_steps,
        }
        if config:
            checkpoint.update(config)
        torch.save(checkpoint, self.checkpoint_path)

    def classify_patient_readings(
        self,
        patient_reading_indices: Dict[str, List[int]],
        readings: List[dict],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch-classify patient readings using TabNet or NEWS2 fallback."""
        n = len(readings)
        if n == 0:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32),
                np.empty((0, N_FEATURES), dtype=np.float32),
            )
        if self.is_ready and self.model is not None:
            X = self.impute_all_patients(patient_reading_indices, readings)
            with self._lock:
                self.model.eval()
                with torch.no_grad():
                    status_logits, _, att = self.model(X, return_attention=True)
                    probs = F.softmax(status_logits, dim=1)
                    indices_t = probs.argmax(dim=1)
                    confs_t = probs.gather(1, indices_t.unsqueeze(1)).squeeze(1)
            return (
                indices_t.cpu().numpy(),
                confs_t.cpu().numpy(),
                att.cpu().numpy() if att is not None
                else np.full((n, N_FEATURES), 1.0 / N_FEATURES, dtype=np.float32),
            )

        indices = np.zeros(n, dtype=np.int64)
        confidences = np.full(n, 0.80, dtype=np.float32)
        attention = np.full((n, N_FEATURES), 1.0 / N_FEATURES, dtype=np.float32)
        for i, r in enumerate(readings):
            indices[i] = LABEL_TO_IDX[derive_severity(r)]
        return indices, confidences, attention

    def impute_all_patients(
        self,
        patient_reading_indices: Dict[str, List[int]],
        normalized_readings: List[dict],
    ) -> torch.Tensor:
        X_np = readings_to_base_matrix(normalized_readings)
        return self.ring_buffer.impute_patients_batch(patient_reading_indices, X_np)

    # 7-day lookahead risk prediction (Stage-1 fallback)
    def predict_risk(self, patient_id: str, window_rows: List[dict]) -> Optional[dict]:
        if len(window_rows) < WINDOW_DAYS or not self.is_ready or self.model is None:
            return None

        # daily summary rows use different column names than raw readings
        mapped_rows = []
        for r in window_rows:
            mapped = r.copy()
            if "avg_heart_rate" in mapped and "heart_rate" not in mapped:
                mapped["heart_rate"]   = mapped.pop("avg_heart_rate")
                mapped["systolic_bp"]  = mapped.pop("avg_systolic", None)
                mapped["diastolic_bp"] = mapped.pop("avg_diastolic", None)
                mapped["body_temp"]    = mapped.pop("avg_temp", None)
                mapped["spo2"]         = mapped.pop("avg_spo2", None)
                mapped["activity"]     = mapped.pop("dominant_activity", 0)
            mapped_rows.append(mapped)

        raw_np = np.stack([reading_to_vec(r) for r in mapped_rows], axis=0)
        tmp_buf = DeviceRingBuffer(buffer_size=len(mapped_rows))
        imputed = tmp_buf.batch_impute(str(patient_id), raw_np)

        self.model.eval()
        with torch.no_grad():
            status_logits, risk_logits, attention = self.model(imputed, return_attention=True)
            risk_probs = torch.sigmoid(risk_logits.squeeze(-1))
            risk_prob  = float(risk_probs.mean().item())
            peak_day   = int(risk_probs.argmax().item())
            peak_score = float(risk_probs.max().item())

        att = attention[peak_day].cpu().numpy() if attention is not None else np.zeros(N_FEATURES)
        top_factors = [FEATURE_NAMES[i] for i in np.argsort(att)[-3:][::-1]]

        return {
            "risk_label":  "HIGH RISK" if risk_prob >= RISK_LABEL_THRESHOLD else "LOW RISK",
            "risk_score":  round(risk_prob, 4),
            "peak_score":  round(peak_score, 4),
            "peak_day":    peak_day,
            "model":       "Hearth Model",
            "top_factors": top_factors,
        }

    def _load_training_readings(
        self, max_samples: int, sensor_db_path: Optional[str] = None
    ) -> List[dict]:
        from data import logger as data_logger
        dates = data_logger.get_dates_available(db_path=sensor_db_path)
        if not dates:
            return []
        all_readings: List[dict] = []
        for date in dates[:60]:
            all_readings.extend(
                data_logger.get_readings_for_date(date, db_path=sensor_db_path)
            )
            if len(all_readings) >= max_samples:
                break
        return all_readings

    def _build_training_features(
        self, all_readings: List[dict]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        from datetime import date as _date

        df = pd.DataFrame(all_readings).reset_index(drop=True)
        df["status"] = derive_severity_vectorized(df)

        if "sim_date" not in df.columns:
            if "timestamp" in df.columns:
                df["sim_date"] = df["timestamp"].astype(str).str.slice(0, 10)
            else:
                df["sim_date"] = ""
        elif "timestamp" in df.columns:
            missing_date = df["sim_date"].isna() | (df["sim_date"].astype(str).str.strip() == "")
            if missing_date.any():
                df.loc[missing_date, "sim_date"] = (
                    df.loc[missing_date, "timestamp"].astype(str).str.slice(0, 10)
                )

        date_to_ord: Dict[str, Optional[int]] = {}
        for d_str in df["sim_date"].dropna().unique():
            try:
                date_to_ord[d_str] = _date.fromisoformat(str(d_str)[:10]).toordinal()
            except ValueError:
                date_to_ord[d_str] = None

        ordinals_arr = df["sim_date"].map(date_to_ord).tolist()
        y_risk = np.zeros(len(df), dtype=np.float32)
        for _, grp in df.groupby("patient_id", sort=False):
            idxs = grp.index.tolist()
            statuses = grp["status"].values
            crit_ordinals = {
                ordinals_arr[orig_idx]
                for orig_idx, st in zip(idxs, statuses)
                if st == "Critical" and ordinals_arr[orig_idx] is not None
            }
            if not crit_ordinals:
                continue
            risk_ordinals = {
                c_ord - offset
                for c_ord in crit_ordinals
                for offset in range(1, LOOKAHEAD_DAYS + 1)
            }
            for orig_idx in idxs:
                d_ord = ordinals_arr[orig_idx]
                if d_ord is not None and d_ord in risk_ordinals:
                    y_risk[orig_idx] = 1.0

        # Coerce vital columns to float64 (Pandas 3.0 safe) and impute per-patient
        # rolling medians BEFORE computing deltas to match live DeviceRingBuffer.
        for col_name in VITALS:
            if col_name in df.columns:
                df[col_name] = pd.to_numeric(df[col_name], errors="coerce").astype(np.float64)
            else:
                df[col_name] = np.nan

        nan_before = int(df[VITALS].isna().sum().sum())
        grouped = df.groupby("patient_id", sort=False)
        for col_name in VITALS:
            fallback = CLINICAL_MEDIANS[col_name]
            df[col_name] = grouped[col_name].transform(
                lambda s, fb=fallback: s.fillna(
                    s.shift(1).rolling(RING_BUFFER_SIZE, min_periods=1).median()
                ).fillna(fb)
            )
        if nan_before:
            print(f"       Per-patient rolling-median imputation: {nan_before:,} NaN cells filled")

        # Compute deltas on the imputed per-patient series (matching live inference)
        grouped = df.groupby("patient_id", sort=False)
        hr_roll_med = grouped["heart_rate"].transform(
            lambda s: s.rolling(RING_BUFFER_SIZE, min_periods=1).median()
        )
        spo2_roll_med = grouped["spo2"].transform(
            lambda s: s.rolling(RING_BUFFER_SIZE, min_periods=1).median()
        )
        delta_hr_norm = ((df["heart_rate"] - hr_roll_med) / 50.0).to_numpy(dtype=np.float32)
        delta_spo2_norm = ((df["spo2"] - spo2_roll_med) / 10.0).to_numpy(dtype=np.float32)

        X = np.empty((len(df), N_FEATURES), dtype=np.float32)
        for j, vital in enumerate(VITALS):
            lo, hi = VITAL_BOUNDS[vital]
            arr = df[vital].to_numpy(dtype=np.float32)
            X[:, j] = np.clip((arr - lo) / (hi - lo + 1e-8), 0.0, 1.0)

        act_raw = df["activity"] if "activity" in df.columns else pd.Series(0, index=df.index)
        act_arr = np.fromiter((coerce_activity(v) for v in act_raw), dtype=np.float32, count=len(df))
        X[:, N_VITALS] = act_arr / 5.0
        X[:, N_VITALS + 1] = delta_hr_norm
        X[:, N_VITALS + 2] = delta_spo2_norm

        norm_fallback = np.array([
            _normalize(CLINICAL_MEDIANS[k], k) if k in VITAL_BOUNDS
            else float(CLINICAL_MEDIANS.get(k, 0.0))
            for k in FEATURE_NAMES
        ], dtype=np.float32)
        for j in range(N_FEATURES):
            nan_mask = np.isnan(X[:, j])
            if nan_mask.any():
                X[nan_mask, j] = float(norm_fallback[j])

        y_status = df["status"].map(lambda s: LABEL_TO_IDX.get(s, 0)).to_numpy(dtype=np.int64)
        return X, y_status, y_risk

    def _resample_training_split(
        self, X_train: np.ndarray, y_status_train: np.ndarray, y_risk_train: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.under_sampling import RandomUnderSampler
            from imblearn.pipeline import Pipeline as ImbPipeline

            unique_tr, counts_tr = np.unique(y_status_train, return_counts=True)
            minority_counts = counts_tr[unique_tr != 0]
            max_minority = int(max(minority_counts) if len(minority_counts) > 0 else counts_tr[0])
            healthy_target = (
                max(max_minority * 2, int(counts_tr[unique_tr == 0][0] * 0.4))
                if 0 in unique_tr else max_minority * 2
            )
            minority_target = max(max_minority, int(healthy_target * 0.5))

            over_strategy = {}
            under_strategy = {}
            for idx, cnt in zip(unique_tr, counts_tr):
                if idx == 0:
                    under_strategy[idx] = min(int(cnt), healthy_target)
                else:
                    over_strategy[idx] = max(int(cnt), minority_target)

            steps = []
            if over_strategy and len(minority_counts) > 0:
                k_nb = min(5, int(min(minority_counts)) - 1) if int(min(minority_counts)) > 1 else 1
                steps.append(("over", SMOTE(sampling_strategy=over_strategy, random_state=42, k_neighbors=k_nb)))
            if under_strategy:
                steps.append(("under", RandomUnderSampler(sampling_strategy=under_strategy, random_state=42)))

            if steps:
                X_train_aug = np.column_stack([X_train, y_risk_train])
                pipeline = ImbPipeline(steps=steps)
                X_resampled, y_status_train = pipeline.fit_resample(X_train_aug, y_status_train)
                X_train = X_resampled[:, :-1].astype(np.float32)
                y_risk_train = X_resampled[:, -1].astype(np.float32)

                unique_rs, counts_rs = np.unique(y_status_train, return_counts=True)
                print("       Class distribution after resampling:")
                for idx, cnt in zip(unique_rs, counts_rs):
                    print(f"         {IDX_TO_LABEL[idx]}: {cnt:,} ({cnt/len(y_status_train)*100:.1f}%)")
        except ImportError:
            print("       [WARN] imbalanced-learn not installed — skipping SMOTE. "
                  "Install with: pip install imbalanced-learn")
        except Exception as e:
            print(f"       [WARN] SMOTE resampling failed ({e}), continuing with original data.")
        return X_train, y_status_train, y_risk_train

    def _evaluate_and_report(
        self, train_loader: DataLoader, test_loader: DataLoader, best_recall: float
    ):
        from sklearn.metrics import (
            confusion_matrix,
            precision_score,
            recall_score,
            f1_score,
        )

        self.model.eval()
        train_preds_all, train_labels_all = [], []
        with torch.no_grad():
            for batch_x, batch_y_status, _ in train_loader:
                status_logits, _, _ = self.model(batch_x.to(DEVICE))
                train_preds_all.extend(status_logits.argmax(dim=1).cpu().numpy())
                train_labels_all.extend(batch_y_status.numpy())
        train_accuracy = float(
            (np.array(train_preds_all) == np.array(train_labels_all)).mean()
        ) if train_labels_all else 0.0

        # Re-evaluate the reloaded best checkpoint on test_loader (not stale final epoch)
        all_preds_list, all_labels_list = [], []
        att_sum = np.zeros(N_FEATURES, dtype=np.float64)
        att_count = 0
        with torch.no_grad():
            for batch_x, batch_y_status, _ in test_loader:
                status_logits, _, att_batch = self.model(batch_x.to(DEVICE), return_attention=True)
                all_preds_list.extend(status_logits.argmax(dim=1).cpu().numpy())
                all_labels_list.extend(batch_y_status.numpy())
                if att_batch is not None:
                    att_sum += att_batch.cpu().numpy().sum(axis=0)
                    att_count += att_batch.shape[0]

        all_preds = np.array(all_preds_list, dtype=np.int64)
        all_labels = np.array(all_labels_list, dtype=np.int64)
        test_accuracy = float((all_preds == all_labels).mean()) if len(all_labels) else 0.0
        avg_importance = (
            att_sum / att_count if att_count > 0 else np.ones(N_FEATURES) / N_FEATURES
        )

        all_class_ids = list(range(NUM_CLASSES))
        class_names = [IDX_TO_LABEL[i] for i in all_class_ids]

        cm       = confusion_matrix(all_labels, all_preds, labels=all_class_ids)
        prec_w   = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
        rec_w    = recall_score(all_labels,    all_preds, average="weighted", zero_division=0)
        f1_w     = f1_score(all_labels,        all_preds, average="weighted", zero_division=0)
        prec_per = precision_score(all_labels, all_preds, labels=all_class_ids, average=None, zero_division=0)
        rec_per  = recall_score(all_labels,    all_preds, labels=all_class_ids, average=None, zero_division=0)

        healthy_idx = LABEL_TO_IDX["Healthy"]
        tp_h = cm[healthy_idx, healthy_idx]
        fn_h = cm[healthy_idx, :].sum() - tp_h
        fp_h = cm[:, healthy_idx].sum() - tp_h
        tn_h = cm.sum() - tp_h - fn_h - fp_h
        healthy_specificity = tn_h / (tn_h + fp_h) if (tn_h + fp_h) > 0 else 0.0

        critical_idx = LABEL_TO_IDX["Critical"]
        overall_crit_recall = rec_per[critical_idx]
        overfit_gap = train_accuracy - test_accuracy

        print("\n" + "=" * 60)
        print("  HEARTH AI — Post-Training Evaluation Report")
        print("=" * 60)
        print("\n  [Accuracy]")
        print(f"    Training Accuracy:   {train_accuracy*100:.2f}%")
        print(f"    Testing  Accuracy:   {test_accuracy*100:.2f}%")
        print(f"    Overall  Accuracy:   {test_accuracy*100:.2f}%")
        print(f"    Overfitting Gap:     {overfit_gap*100:+.2f}%  "
              f"({'minimal' if abs(overfit_gap) < 0.05 else 'moderate' if abs(overfit_gap) < 0.10 else 'significant'})")
        print("\n  [Weighted Metrics]")
        print(f"    Weighted F1 Score:   {f1_w:.4f}")
        print(f"    Weighted Precision:  {prec_w:.4f}")
        print(f"    Weighted Recall:     {rec_w:.4f}")
        print("\n  [Per-Class Precision & Recall]")
        print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10}  Note")
        print(f"  {'-'*50}")
        for i, cname in enumerate(class_names):
            note = ""
            if prec_per[i] == max(prec_per) and rec_per[i] == max(rec_per):
                note = "<-- most reliable"
            elif prec_per[i] == min(prec_per) or rec_per[i] == min(rec_per):
                note = "<-- least reliable"
            print(f"  {cname:<12} {prec_per[i]:>10.4f} {rec_per[i]:>10.4f}  {note}")
        print("\n  [Healthy Class Specificity]")
        print(f"    Specificity:         {healthy_specificity:.4f}  (TN={tn_h:,}  FP={fp_h:,})")
        print("\n  [Overall Critical Recall]")
        print(f"    Critical Recall:     {overall_crit_recall*100:.2f}%  "
              f"(best across all epochs: {best_recall*100:.2f}%)")
        print("\n  [Feature Importance]")
        sorted_feats = sorted(zip(FEATURE_NAMES, avg_importance), key=lambda x: x[1], reverse=True)
        print(f"  {'Feature':<16} {'Importance':>10}")
        print(f"  {'-'*30}")
        for fname, fimp in sorted_feats:
            print(f"  {fname:<16} {fimp:>10.4f}")
        print("\n  [False Alarm Rate  (FAR = FP / (FP + TN), per class)]")
        print(f"  {'Class':<12} {'FAR':>8} {'FP':>8} {'TN':>10}  Interpretation")
        print(f"  {'-'*58}")
        for i, cname in enumerate(class_names):
            tp_i = cm[i, i]
            fn_i = cm[i, :].sum() - tp_i
            fp_i = cm[:, i].sum() - tp_i
            tn_i = cm.sum() - tp_i - fn_i - fp_i
            far_i = fp_i / (fp_i + tn_i) if (fp_i + tn_i) > 0 else 0.0
            interp = (
                "very low false alarm" if far_i < 0.02 else
                "low false alarm"      if far_i < 0.05 else
                "moderate false alarm" if far_i < 0.10 else
                "HIGH false alarm rate"
            )
            print(f"  {cname:<12} {far_i:>8.4f} {fp_i:>8,} {tn_i:>10,}  {interp}")
        print("\n" + "=" * 60)
        print("  Training Complete!")
        print("=" * 60)

    def train_from_db(
        self,
        max_samples: int = 500_000,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        output_path: Optional[str] = None,
        sensor_db_path: Optional[str] = None,
    ):
        from sklearn.model_selection import train_test_split

        if output_path is not None:
            self.checkpoint_path = output_path

        print("\n" + "=" * 60)
        print("  HEARTH AI — Model Training")
        print("=" * 60)
        print(f"  Device: {_DEVICE_LABEL.get(DEVICE.type, DEVICE.type)}")
        print(f"  Batch Size: {batch_size}")

        print("\n[1/4] Loading training data...")
        all_readings = self._load_training_readings(max_samples, sensor_db_path=sensor_db_path)
        if not all_readings:
            print("[ERROR] No data in database. Generate data first.")
            return
        if len(all_readings) < 1000:
            print(f"[ERROR] Insufficient data ({len(all_readings)} readings).")
            return
        print(f"       Loaded {len(all_readings):,} readings")

        print("\n[2/4] Building feature matrix with temporal deltas...")
        X, y_status, y_risk = self._build_training_features(all_readings)
        print(f"       Features: {X.shape[0]:,} samples × {X.shape[1]} features")
        unique, counts = np.unique(y_status, return_counts=True)
        print("       Class distribution:")
        for idx, cnt in zip(unique, counts):
            print(f"         {IDX_TO_LABEL[idx]}: {cnt:,} ({cnt/len(y_status)*100:.1f}%)")

        stratify_arg = y_status if (len(unique) > 1 and min(counts) >= 2) else None
        X_train, X_test, y_status_train, y_status_test, y_risk_train, y_risk_test = train_test_split(
            X, y_status, y_risk, test_size=0.2, random_state=42, stratify=stratify_arg
        )
        X_train, y_status_train, y_risk_train = self._resample_training_split(
            X_train, y_status_train, y_risk_train
        )

        _pin = DEVICE.type == "cuda"
        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train,        dtype=torch.float32),
                torch.tensor(y_status_train, dtype=torch.long),
                torch.tensor(y_risk_train,   dtype=torch.float32),
            ),
            batch_size=batch_size, shuffle=True,
            drop_last=len(X_train) > batch_size,
            pin_memory=_pin, num_workers=0,
        )
        test_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_test,        dtype=torch.float32),
                torch.tensor(y_status_test, dtype=torch.long),
                torch.tensor(y_risk_test,   dtype=torch.float32),
            ),
            batch_size=batch_size, shuffle=False, pin_memory=_pin, num_workers=0,
        )

        print("\n[3/4] Initializing model...")
        self.model = TabNet(
            input_dim=N_FEATURES, output_dim=NUM_CLASSES,
            n_d=32, n_a=32, n_steps=5, gamma=1.5, virtual_batch_size=256,
        ).to(DEVICE)

        criterion = FocalLoss(gamma=2.0)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

        print("\n[4/4] Training with Focal Loss...")
        best_recall = 0.0
        best_crit_f2 = -1.0

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            for batch_x, batch_y_status, batch_y_risk in train_loader:
                batch_x        = batch_x.to(DEVICE)
                batch_y_status = batch_y_status.to(DEVICE)
                batch_y_risk   = batch_y_risk.to(DEVICE)
                optimizer.zero_grad()
                status_logits, risk_logits, _ = self.model(batch_x)
                loss_status = criterion(status_logits, batch_y_status)
                loss_risk   = F.binary_cross_entropy_with_logits(risk_logits.squeeze(-1), batch_y_risk)
                loss        = loss_status + loss_risk
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            self.model.eval()
            ep_preds, ep_labels = [], []
            with torch.no_grad():
                for batch_x, batch_y_status, _ in test_loader:
                    status_logits, _, _ = self.model(batch_x.to(DEVICE))
                    ep_preds.extend(status_logits.argmax(dim=1).cpu().numpy())
                    ep_labels.extend(batch_y_status.numpy())

            ep_preds_arr  = np.array(ep_preds)
            ep_labels_arr = np.array(ep_labels)
            accuracy      = float((ep_preds_arr == ep_labels_arr).mean())
            critical_mask = ep_labels_arr == 2
            pred_crit_mask = ep_preds_arr == 2
            tp_c = float((critical_mask & pred_crit_mask).sum())
            critical_recall = tp_c / float(critical_mask.sum()) if critical_mask.sum() > 0 else 0.0
            critical_prec   = tp_c / float(pred_crit_mask.sum()) if pred_crit_mask.sum() > 0 else 0.0
            denom_f2 = 4.0 * critical_prec + critical_recall
            crit_f2 = (5.0 * critical_prec * critical_recall / denom_f2) if denom_f2 > 0 else accuracy
            avg_loss      = total_loss / max(1, len(train_loader))

            best_recall = float(max(best_recall, critical_recall))

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(
                    f"       Epoch {epoch+1:2d}/{epochs} | Loss: {avg_loss:.4f} | "
                    f"Acc: {accuracy*100:.1f}% | Crit Rec: {critical_recall*100:.1f}% | "
                    f"Crit Prec: {critical_prec*100:.1f}% | Crit F2: {crit_f2:.4f}"
                )

            if epoch == 0 or crit_f2 > best_crit_f2:
                best_crit_f2 = float(crit_f2)
                self._save({
                    "best_critical_recall": float(critical_recall),
                    "best_critical_f2":     float(best_crit_f2),
                })

            scheduler.step(crit_f2)

        self._load()
        if not self.is_ready or self.model is None:
            print("[ERROR] Trained Stage-1 checkpoint could not be reloaded.")
            return
        self._evaluate_and_report(train_loader, test_loader, best_recall)


_engine_instance: Optional[TabNetEngine] = None
_engine_lock = threading.Lock()


def get_engine() -> TabNetEngine:
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = TabNetEngine()
    return _engine_instance


if __name__ == "__main__":
    import argparse
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Train Hearth Model")
    parser.add_argument("--epochs",      type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size",  type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-samples", type=int, default=500000)
    parser.add_argument("--output",      type=str, default=None)
    parser.add_argument("--sensor-db",   type=str, default=None)
    args = parser.parse_args()
    get_engine().train_from_db(
        max_samples=args.max_samples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_path=args.output,
        sensor_db_path=args.sensor_db,
    )
