from __future__ import annotations

import math
import os
import sys
from typing import Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (
    CTX_ACT_DECLINE_DANGER, CTX_ACT_DECLINE_WARN,
    CTX_CONF_TREND_DANGER, CTX_CONF_TREND_WARN,
    CTX_CRIT_ESC_DANGER, CTX_CRIT_ESC_WARN,
    CTX_CRIT_RATIO_DANGER, CTX_CRIT_RATIO_WARN,
    CTX_DANGER_DANGER, CTX_DANGER_WARN,
    CTX_FEVER_DANGER, CTX_FEVER_WARN,
    CTX_HIGH_HR_DANGER, CTX_HIGH_HR_WARN,
    CTX_HR_MISMATCH_DANGER, CTX_HR_MISMATCH_WARN,
    CTX_LOW_SPO2_DANGER, CTX_LOW_SPO2_WARN,
    WINDOW_DAYS,
)
from constants import VITALS, coerce_activity
from data import logger as data_logger
from model.engine import CHECKPOINT_PATH
from model.predictor import RISK_CHECKPOINT_PATH, engineer_features_from_window

# Permissive ingestion bounds aligned with constants.VITAL_BOUNDS & data/generator.py
_INGEST_BOUNDS = {
    "heart_rate":   (0.0,  250.0),
    "systolic_bp":  (40.0, 300.0),
    "diastolic_bp": (20.0, 200.0),
    "body_temp":    (30.0,  44.0),
    "spo2":         (40.0, 100.0),
}


def validate_sensor_reading(reading: dict) -> dict:
    """Validate and sanitize a raw sensor reading dict; raises ValueError if malformed."""
    if not isinstance(reading, dict):
        raise ValueError("Reading must be a JSON object")

    raw_pid = reading.get("patient_id")
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid patient_id: {raw_pid!r}") from exc
    if pid <= 0:
        raise ValueError(f"patient_id must be positive, got {pid}")

    clean = {
        "patient_id": pid,
        "timestamp": str(reading.get("timestamp", "")),
        "activity": coerce_activity(reading.get("activity", 0)),
    }

    for vital in VITALS:
        val = reading.get(vital)
        if val is None:
            clean[vital] = None
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {vital}: {val!r}") from exc
        if math.isnan(fval) or math.isinf(fval):
            clean[vital] = None
            continue
        lo, hi = _INGEST_BOUNDS[vital]
        if not (lo <= fval <= hi):
            raise ValueError(f"{vital}={fval} outside bounds [{lo}, {hi}]")
        clean[vital] = fval

    sbp = clean.get("systolic_bp")
    dbp = clean.get("diastolic_bp")
    if sbp is not None and dbp is not None and dbp >= sbp:
        raise ValueError(f"diastolic_bp ({dbp}) must be less than systolic_bp ({sbp})")

    return clean


def get_model_statuses() -> dict:
    model_status = "loaded" if os.path.exists(CHECKPOINT_PATH) else "missing"
    if os.path.exists(RISK_CHECKPOINT_PATH):
        predictor_status = "loaded"
    elif model_status == "loaded":
        predictor_status = "fallback"
    else:
        predictor_status = "missing"
    return {"model_status": model_status, "predictor_status": predictor_status}


def get_patient_detail(patient_id, history_days: int = 30) -> dict:
    history = data_logger.get_patient_history(patient_id, history_days)
    predictions = data_logger.get_predictions_for_patient(patient_id, 10)
    critical_tl = [
        {
            "sim_date": h["sim_date"],
            "critical_count": h.get("critical_count", 0),
            "total_readings": h.get("total_readings", 0),
        }
        for h in history
    ]
    return {
        "current_status":    history[-1] if history else None,
        "history":           history,
        "predictions":       predictions,
        "critical_timeline": critical_tl,
        "vitals_trend": {
            "dates":        [h["sim_date"] for h in history],
            "heart_rate":   [h.get("avg_heart_rate") for h in history],
            "systolic_bp":  [h.get("avg_systolic") for h in history],
            "diastolic_bp": [h.get("avg_diastolic") for h in history],
            "body_temp":    [h.get("avg_temp") for h in history],
            "spo2":         [h.get("avg_spo2") for h in history],
        },
    }


def get_system_health() -> dict:
    patients = data_logger.get_all_result_patient_ids()
    dates = data_logger.get_dates_available()
    statuses = get_model_statuses()
    db_size_mb = round(
        sum(
            os.path.getsize(p)
            for p in (data_logger.SENSOR_DB_PATH, data_logger.RESULTS_DB_PATH)
            if os.path.exists(p)
        ) / (1024 * 1024),
        2,
    )
    return {
        "total_patients":   len(patients),
        "days_processed":   len(dates),
        "model_status":     statuses["model_status"],
        "predictor_status": statuses["predictor_status"],
        "db_size_mb":       db_size_mb,
    }


def compute_context_metrics_from_window(rows: list) -> Optional[dict]:
    if not rows or len(rows) < 3:
        return None

    feats = engineer_features_from_window(rows[-WINDOW_DAYS:])

    def _sev(val, warn_lo, danger_lo):
        if val >= danger_lo:
            return "danger"
        if val >= warn_lo:
            return "warning"
        return "normal"

    result = {
        "resting_high_hr_days":  {"value": (v := feats.get("resting_high_hr_days",  0)), "severity": _sev(v, CTX_HIGH_HR_WARN,  CTX_HIGH_HR_DANGER)},
        "low_spo2_days":         {"value": (v := feats.get("low_spo2_days",         0)), "severity": _sev(v, CTX_LOW_SPO2_WARN, CTX_LOW_SPO2_DANGER)},
        "fever_days":            {"value": (v := feats.get("fever_days",            0)), "severity": _sev(v, CTX_FEVER_WARN,    CTX_FEVER_DANGER)},
        "spo2_temp_danger_days": {"value": (v := feats.get("spo2_temp_danger_days", 0)), "severity": _sev(v, CTX_DANGER_WARN,   CTX_DANGER_DANGER)},
    }

    v = feats.get("critical_escalation", 0)
    result["critical_escalation"] = {
        "value": round(v, 4),
        "severity": "danger" if v > CTX_CRIT_ESC_DANGER else "warning" if v > CTX_CRIT_ESC_WARN else "normal",
    }

    v = feats.get("activity_decline", 0)
    result["activity_decline"] = {
        "value": round(v, 4),
        "severity": "danger" if v <= CTX_ACT_DECLINE_DANGER else "warning" if v <= CTX_ACT_DECLINE_WARN else "normal",
    }

    v = feats.get("hr_activity_mismatch", 0)
    result["hr_activity_mismatch"] = {
        "value": round(v, 2),
        "severity": "normal" if v < CTX_HR_MISMATCH_WARN else "warning" if v <= CTX_HR_MISMATCH_DANGER else "danger",
    }

    result["max_systolic_slope"] = {"value": round(feats.get("max_systolic_slope", 0), 4)}
    result["spo2_min_slope"]     = {"value": round(feats.get("spo2_min_slope",     0), 4)}

    v = feats.get("critical_ratio", 0)
    result["critical_ratio"] = {
        "value": round(v, 4),
        "severity": "normal" if v < CTX_CRIT_RATIO_WARN else "warning" if v <= CTX_CRIT_RATIO_DANGER else "danger",
    }

    v = feats.get("confidence_trend", 0)
    result["confidence_trend"] = {
        "value": round(v, 4),
        "severity": "danger" if v <= CTX_CONF_TREND_DANGER else "warning" if v <= CTX_CONF_TREND_WARN else "normal",
    }

    for vital in VITALS:
        result[f"{vital}_slope"] = {"value": round(feats.get(f"{vital}_slope", 0), 4)}

    return result


# Backward-compatible aliases (no asyncio.run overhead)
get_patient_detail_sync = get_patient_detail
get_system_health_sync = get_system_health
