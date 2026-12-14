# Model architecture and clinical reference constants — fixed medical/ML values.
# Operational settings (ports, thresholds, training params) live in config.py.

from typing import Any, Dict, List, Tuple

# vital sign feature set
VITALS: List[str] = ["heart_rate", "systolic_bp", "diastolic_bp", "body_temp", "spo2"]
N_VITALS           = len(VITALS)
FEATURE_NAMES: List[str] = VITALS + ["activity", "delta_hr", "delta_spo2"]
N_FEATURES         = len(FEATURE_NAMES)

# clinical normalisation bounds (min-max scaling to [0, 1])
VITAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "heart_rate":   (20.0,  220.0),
    "systolic_bp":  (50.0,  280.0),
    "diastolic_bp": (25.0,  160.0),
    "body_temp":    (33.0,   43.0),
    "spo2":         (50.0,  100.0),
}

# classification labels
LABEL_TO_IDX: Dict[str, int] = {"Healthy": 0, "Unhealthy": 1, "Critical": 2}
IDX_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_IDX.items()}
NUM_CLASSES = 3

# population-level fallback medians (used when no patient history exists)
CLINICAL_MEDIANS: Dict[str, float] = {
    "heart_rate":   72.0,
    "systolic_bp":  120.0,
    "diastolic_bp": 80.0,
    "body_temp":    36.6,
    "spo2":         97.0,
    "activity":     1.5,
    "delta_hr":     0.0,
    "delta_spo2":   0.0,
}

_ACTIVITY_STR_MAP: Dict[str, int] = {
    "resting": 0,
    "sedentary": 0,
    "sleeping": 0,
    "low": 1,
    "mild": 1,
    "light": 1,
    "moderate": 2,
    "walking": 3,
    "active": 3,
    "vigorous": 4,
    "intense": 5,
}


def coerce_activity(val: Any) -> int:
    """Coerce numeric or string activity indicator into integer level [0, 5]."""
    if val is None:
        return 0
    if isinstance(val, bool):
        return 3 if val else 0
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _ACTIVITY_STR_MAP:
            return _ACTIVITY_STR_MAP[key]
        try:
            return max(0, min(5, int(float(key))))
        except ValueError:
            return 0
    try:
        f = float(val)
        if f != f:  # NaN
            return 0
        return max(0, min(5, int(round(f))))
    except (TypeError, ValueError):
        return 0


def news2_score(hr: float, sbp: float, temp: float, spo2: float,
                is_active: bool = False,
                exertion_bias_hr: float = 15.0,
                exertion_bias_sbp: float = 15.0) -> Tuple[int, int]:
    """Contiguous NEWS2-style vital scoring with no float interval gaps."""
    eff_hr  = max(hr  - exertion_bias_hr,  25.0) if is_active else hr
    eff_sbp = max(sbp - exertion_bias_sbp, 50.0) if is_active else sbp
    score, max_single = 0, 0

    if eff_hr <= 40.0 or eff_hr > 130.0:
        s = 3
    elif eff_hr > 110.0:
        s = 2
    elif eff_hr <= 50.0 or eff_hr > 90.0:
        s = 1
    else:
        s = 0
    score += s
    max_single = max(max_single, s)

    if spo2 <= 91.0:
        s = 3
    elif spo2 <= 93.0:
        s = 2
    elif spo2 <= 95.0:
        s = 1
    else:
        s = 0
    score += s
    max_single = max(max_single, s)

    if eff_sbp <= 90.0 or eff_sbp >= 220.0:
        s = 3
    elif eff_sbp <= 100.0:
        s = 2
    elif eff_sbp <= 110.0:
        s = 1
    else:
        s = 0
    score += s
    max_single = max(max_single, s)

    if temp <= 35.0:
        s = 3
    elif temp > 39.0:
        s = 2
    elif temp <= 36.0 or temp > 38.0:
        s = 1
    else:
        s = 0
    score += s
    max_single = max(max_single, s)

    return score, max_single


def classify_severity(hr: float, sbp: float, temp: float, spo2: float,
                      is_active: bool = False,
                      exertion_bias_hr: float = 15.0,
                      exertion_bias_sbp: float = 15.0) -> str:
    """Single source of truth for NEWS2 + geriatric tachycardia/hypotension escalation."""
    score, max_single = news2_score(
        hr, sbp, temp, spo2,
        is_active=is_active,
        exertion_bias_hr=exertion_bias_hr,
        exertion_bias_sbp=exertion_bias_sbp,
    )
    if score >= 5 or max_single >= 3:
        return "Critical"
    if score >= 2:
        eff_hr  = max(hr  - exertion_bias_hr,  25.0) if is_active else hr
        eff_sbp = max(sbp - exertion_bias_sbp, 50.0) if is_active else sbp
        if eff_hr > 90.0 and eff_sbp < 110.0:
            return "Critical"
        return "Unhealthy"
    return "Healthy"
