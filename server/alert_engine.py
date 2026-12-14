import collections
from datetime import datetime
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from config import DEBOUNCE_THRESHOLD, MAX_ALERTS
from data import logger as data_logger

_MAX_TRACKED_PATIENTS = 10_000

_alert_queue: collections.deque = collections.deque(maxlen=MAX_ALERTS)
_predictive_queue: collections.deque = collections.deque(maxlen=MAX_ALERTS)
_patient_critical_streak: "collections.OrderedDict[tuple, int]" = collections.OrderedDict()
_patient_last_tick: "collections.OrderedDict[tuple, int]" = collections.OrderedDict()

_queue_lock = threading.Lock()
_predictive_lock = threading.Lock()
_streak_lock = threading.Lock()


def _lru_set(store: "collections.OrderedDict", key, value):
    if key in store:
        store.move_to_end(key)
    elif len(store) >= _MAX_TRACKED_PATIENTS:
        store.popitem(last=False)
    store[key] = value


def reset_state():
    """Clear in-memory streaks and alert queues (used in tests)."""
    with _streak_lock:
        _patient_critical_streak.clear()
        _patient_last_tick.clear()
    with _queue_lock:
        _alert_queue.clear()
    with _predictive_lock:
        _predictive_queue.clear()


def _evaluate_patient_readings(
    patient_id: int,
    reading_results: Sequence[dict],
    *,
    session_id: Optional[str] = None,
    tick: Optional[int] = None,
    tick_time: Optional[str] = None,
) -> Tuple[Optional[dict], Optional[tuple]]:
    key = (session_id, patient_id)
    trigger_count = 0
    critical_count = 0
    best_reading = None
    best_conf = -1.0

    with _streak_lock:
        if session_id is not None and tick is not None:
            last_tick = _patient_last_tick.get(key)
            if last_tick is not None and tick <= last_tick:
                return None, None
            if last_tick is not None and tick != last_tick + 1:
                _patient_critical_streak.pop(key, None)
            _lru_set(_patient_last_tick, key, tick)

        if not reading_results:
            _patient_critical_streak.pop(key, None)
            return None, None

        streak = _patient_critical_streak.get(key, 0)
        for res in reading_results:
            if res.get("status") != "Critical":
                streak = 0
                continue
            critical_count += 1
            streak += 1
            if streak >= DEBOUNCE_THRESHOLD:
                trigger_count += 1
                conf = float(res.get("confidence", 0.0) or 0.0)
                if best_reading is None or conf > best_conf:
                    best_conf = conf
                    best_reading = res
                streak = 0

        if streak > 0:
            _lru_set(_patient_critical_streak, key, streak)
        else:
            _patient_critical_streak.pop(key, None)

    if trigger_count == 0 or best_reading is None:
        return None, None

    ts = tick_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alert = {
        "timestamp":      ts,
        "patient_id":     patient_id,
        "status":         best_reading.get("status", "Critical"),
        "confidence":     round(float(best_reading.get("confidence", 0.0) or 0.0), 4),
        "vitals":         best_reading.get("input_used", {}),
        "critical_count": critical_count,
        "trigger_count":  trigger_count,
    }
    details = {
        "vitals":         alert["vitals"],
        "critical_count": critical_count,
        "trigger_count":  trigger_count,
    }

    live_row = None
    if session_id is not None:
        alert["session_id"] = session_id
        alert["tick"] = tick
        live_row = (
            session_id, tick, ts, patient_id,
            "critical", alert["status"], alert["confidence"], details,
        )
    else:
        details["confidence"] = alert["confidence"]
        data_logger.store_alert(
            patient_id, alert_type="critical",
            severity=alert["status"], details=details,
        )

    with _queue_lock:
        _alert_queue.append(alert)
    return alert, live_row


def check_readings_and_alert(
    patient_id: int,
    reading_results: Sequence[dict],
    *,
    session_id: Optional[str] = None,
    tick: Optional[int] = None,
    tick_time: Optional[str] = None,
) -> Optional[dict]:
    alert, live_row = _evaluate_patient_readings(
        patient_id, reading_results, session_id=session_id, tick=tick, tick_time=tick_time
    )
    if live_row is not None:
        data_logger.store_live_alerts([live_row])
    return alert


def evaluate_readings_batch(
    patient_readings: Sequence[Tuple[int, Sequence[dict]]],
    *,
    session_id: Optional[str] = None,
    tick: Optional[int] = None,
    tick_time: Optional[str] = None,
) -> List[dict]:
    """Evaluate alerts for all patients in a tick and batch-insert into hearth_live.db."""
    alerts: List[dict] = []
    live_rows: List[tuple] = []
    for pid, results in patient_readings:
        alert, live_row = _evaluate_patient_readings(
            pid, results, session_id=session_id, tick=tick, tick_time=tick_time
        )
        if alert is not None:
            alerts.append(alert)
        if live_row is not None:
            live_rows.append(live_row)
    if live_rows:
        data_logger.store_live_alerts(live_rows)
    return alerts


def record_predictive_alerts_batch(
    predictions: Sequence[Tuple[int, dict]],
    *,
    session_id: Optional[str] = None,
    tick: Optional[int] = None,
    tick_time: Optional[str] = None,
) -> List[dict]:
    """Record predictive alerts for all HIGH RISK predictions in one DB transaction."""
    ts = tick_time or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alerts: List[dict] = []
    live_rows: List[tuple] = []

    for patient_id, prediction_result in predictions:
        if prediction_result.get("risk_label") != "HIGH RISK":
            continue
        alert = {
            "timestamp":   ts,
            "patient_id":  patient_id,
            "risk_label":  "HIGH RISK",
            "risk_score":  prediction_result.get("risk_score"),
            "top_factors": prediction_result.get("top_factors"),
        }
        details = {"risk_score": alert["risk_score"], "top_factors": alert["top_factors"]}
        if session_id is not None:
            alert["session_id"] = session_id
            alert["tick"] = tick
            live_rows.append((
                session_id, tick, ts, patient_id,
                "predictive", "HIGH RISK", alert["risk_score"], details,
            ))
        else:
            data_logger.store_alert(
                patient_id, alert_type="predictive", severity="HIGH RISK", details=details
            )
        alerts.append(alert)

    if live_rows:
        data_logger.store_live_alerts(live_rows)
    if alerts:
        with _predictive_lock:
            _predictive_queue.extend(alerts)
    return alerts


def add_predictive_alert(
    patient_id: int,
    prediction_result: dict,
    *,
    session_id: Optional[str] = None,
    tick: Optional[int] = None,
    tick_time: Optional[str] = None,
) -> Optional[dict]:
    res = record_predictive_alerts_batch(
        [(patient_id, prediction_result)],
        session_id=session_id,
        tick=tick,
        tick_time=tick_time,
    )
    return res[0] if res else None


def get_alerts(limit: Optional[int] = None) -> list:
    with _queue_lock:
        alerts = list(reversed(_alert_queue))
    return alerts[:limit] if limit is not None else alerts


def get_predictive_alerts(limit: Optional[int] = None) -> list:
    with _predictive_lock:
        alerts = list(reversed(_predictive_queue))
    return alerts[:limit] if limit is not None else alerts
