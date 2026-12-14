import argparse
from collections import defaultdict, deque
import json
import logging
import os
import re
import secrets
import sys
import threading
import time as _time
import webbrowser

from paths import BASE_DIR, _path

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from flask import Flask, jsonify, request, session
except ImportError:
    print("[ERROR] Flask not installed.  Run:  pip install flask")
    sys.exit(1)

from auth import db as auth_db
from config import DASHBOARD_PORT, RISK_LABEL_THRESHOLD, WINDOW_DAYS
from data import logger as live_db
from model.predictor import get_predictor as _get_predictor
from server import api

logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=os.path.join(BASE_DIR, "static"))
app.json.sort_keys = False
app.secret_key = os.environ.get('HEARTH_SESSION_KEY', secrets.token_hex(16))
app.config.update(
    MAX_CONTENT_LENGTH=1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)

_PUBLIC_API_ENDPOINTS = {'api_auth_status', 'api_login', 'api_logout', 'api_signup'}
_AUTH_RATE_WINDOW = 60.0
_AUTH_RATE_LIMIT = 20
_auth_hits: dict = defaultdict(deque)
_auth_rate_lock = threading.Lock()

_init_lock = threading.Lock()
_app_initted = False
_worker_started = False

_pred_cache: dict = {}
_pred_lock = threading.Lock()
_last_results_mtime: float = -1.0

_health_cache_lock = threading.Lock()
_health_cache: tuple = (0.0, None)


def init_app(start_background: bool = False):
    """Initialize auth DB (and optionally start the historical prediction cache thread)."""
    global _app_initted, _worker_started
    with _init_lock:
        if not _app_initted:
            auth_db.init_db()
            auth_db.create_user('admin', 'adminpassword', 'admin')
            _app_initted = True
        if start_background and not _worker_started:
            threading.Thread(target=_pred_cache_worker, daemon=True, name="pred-cache").start()
            _worker_started = True


def _check_rate_limit(bucket: str) -> bool:
    now = _time.monotonic()
    key = (bucket, request.remote_addr or "local")
    with _auth_rate_lock:
        q = _auth_hits[key]
        while q and now - q[0] > _AUTH_RATE_WINDOW:
            q.popleft()
        if len(q) >= _AUTH_RATE_LIMIT:
            return False
        q.append(now)
        return True


def reset_rate_limits():
    with _auth_rate_lock:
        _auth_hits.clear()


@app.before_request
def _enforce_origin_and_login():
    if not _app_initted:
        init_app(start_background=False)
    if request.method in {'POST', 'PUT', 'PATCH', 'DELETE'}:
        origin = request.headers.get('Origin')
        if origin and origin.rstrip('/') != request.host_url.rstrip('/'):
            return jsonify({'error': 'Cross-origin request rejected'}), 403
    if not request.path.startswith('/api/') or request.endpoint in _PUBLIC_API_ENDPOINTS:
        return None
    if not session.get('username') or session.get('role') not in {'admin', 'guardian'}:
        return jsonify({'error': 'Login required'}), 401


@app.after_request
def _add_security_headers(response):
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('X-Frame-Options', 'DENY')
    response.headers.setdefault('Referrer-Policy', 'same-origin')
    response.headers.setdefault(
        'Content-Security-Policy',
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; "
        "frame-ancestors 'none'",
    )
    return response


def _refresh_pred_cache():
    global _last_results_mtime
    # Skip historical cache recomputation when live mode is active or results DB is unchanged
    if _safe(live_db.get_latest_session, default=None):
        return
    if not os.path.exists(live_db.RESULTS_DB_PATH):
        return
    try:
        mtime = os.path.getmtime(live_db.RESULTS_DB_PATH)
    except OSError:
        return
    if mtime == _last_results_mtime:
        return

    predictor = _safe(_get_predictor)
    if not predictor or not getattr(predictor, 'is_ready', False):
        return
    try:
        pids = _safe(live_db.get_all_result_patient_ids, default=[])
        if not pids:
            _last_results_mtime = mtime
            return
        bulk_windows = _safe(live_db.get_bulk_rolling_windows, pids, WINDOW_DAYS, default={})
        eligible = [
            (int(pid), window)
            for pid, window in bulk_windows.items()
            if len(window) >= WINDOW_DAYS
        ]
        batch_res = predictor.run_predictions_batch(eligible)
        now_str = _time.strftime('%Y-%m-%d %H:%M:%S')
        new_cache = {}
        for pid, result in batch_res.items():
            if result and 'error' not in result:
                window = bulk_windows.get(pid) or bulk_windows.get(str(pid)) or []
                new_cache[int(pid)] = {
                    'patient_id': int(pid),
                    'risk_score': float(result.get('risk_score') or 0),
                    'risk_label': result.get('risk_label', '—'),
                    'top_factors': result.get('top_factors') or [],
                    'model':       result.get('model', 'Hearth Model'),
                    'sim_date':    (window[-1].get('sim_date', '') if window else ''),
                    'computed_at': now_str,
                }
        new_cache['_refreshed_at'] = _time.time()
        with _pred_lock:
            _pred_cache.clear()
            _pred_cache.update(new_cache)
        _last_results_mtime = mtime
    except Exception as exc:
        logger.warning("pred cache refresh failed: %s", exc)


def _pred_cache_worker():
    _time.sleep(4)
    while True:
        start_t = _time.time()
        _refresh_pred_cache()
        elapsed = _time.time() - start_t
        _time.sleep(max(0.0, 8.0 - elapsed))


def _patient_cache_snap() -> dict:
    with _pred_lock:
        return {k: v for k, v in _pred_cache.items() if isinstance(k, int)}


def _safe(fn, *args, default=None, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        logger.warning("GUI helper error: %s", exc)
        return default


def _latest_live_sid(patient_ids=None):
    live_db.init_live_db()
    return live_db.get_latest_session(patient_ids=patient_ids)


def _live_session(patient_ids=None):
    sid = _latest_live_sid(patient_ids=patient_ids)
    return (sid, live_db.get_session_summary(sid, patient_ids=patient_ids)) if sid else (None, {})


def _get_guardian_patients():
    if session.get('role') == 'admin':
        return None
    if session.get('role') == 'guardian' and session.get('username'):
        return auth_db.get_guardian_patients(session['username'])
    return []


def _filter_patients(patients_list, allowed_pids):
    if allowed_pids is None:
        return patients_list
    return [p for p in patients_list if p.get('patient_id') in allowed_pids]


def _get_cached_admin_health() -> dict:
    global _health_cache
    now = _time.monotonic()
    with _health_cache_lock:
        ts, cached = _health_cache
        if cached is not None and now - ts < 30.0:
            return dict(cached)
    fresh = api.get_system_health()
    fresh['live_size_mb'] = (
        round(os.path.getsize(live_db.LIVE_DB_PATH) / (1024 * 1024), 2)
        if os.path.exists(live_db.LIVE_DB_PATH)
        else 0
    )
    with _health_cache_lock:
        _health_cache = (now, dict(fresh))
    return fresh


def _scoped_health(patient_ids, sid=None, summary=None):
    if patient_ids is None:
        health = _get_cached_admin_health()
    else:
        health = live_db.get_history_counts(patient_ids)
        health.update(api.get_model_statuses())
        if sid:
            health['total_patients'] = (summary or {}).get('total_patients', 0)
    health['live_ticks'] = (summary or {}).get('total_ticks', 0)
    health['live_session'] = sid or '—'
    return health


def _compute_tick_stats_from_patients(patients: list, latest_tick: int) -> dict:
    if not patients or not latest_tick:
        return {}

    def _avg(key):
        vals = [p[key] for p in patients if p.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    counts = {}
    for p in patients:
        st = p.get('status') or 'Unknown'
        counts[st] = counts.get(st, 0) + 1
    return {
        'tick': latest_tick,
        'patient_count': len(patients),
        'status_counts': counts,
        'avg_heart_rate': _avg('heart_rate'),
        'avg_systolic': _avg('systolic_bp'),
        'avg_diastolic': _avg('diastolic_bp'),
        'avg_temp': _avg('body_temp'),
        'avg_spo2': _avg('spo2'),
    }


def _scoped_patients(sid, patient_ids):
    if sid:
        patients = live_db.get_latest_patient_states(sid, patient_ids=patient_ids)
        pred_rows = live_db.get_latest_predictions(sid, patient_ids=patient_ids)
        predictions = {row['patient_id']: row for row in pred_rows}
        for row in patients:
            prediction = predictions.get(row['patient_id'])
            row.update(
                risk_score=prediction.get('risk_score') if prediction else None,
                risk_label=prediction.get('risk_label', '—') if prediction else '—',
                worst_status=row.get('worst_status') or row.get('status', 'Unknown'),
                sim_date=row.get('sim_date') or row.get('tick_time', ''),
                avg_heart_rate=row.get('heart_rate'),
                avg_systolic=row.get('systolic_bp'),
                avg_diastolic=row.get('diastolic_bp'),
                avg_temp=row.get('body_temp'),
                avg_spo2=row.get('spo2'),
            )
        return patients, pred_rows

    patients = _filter_patients(live_db.get_all_patients_latest(), patient_ids)
    cache = _patient_cache_snap()
    for row in patients:
        prediction = cache.get(int(row['patient_id']))
        if prediction:
            row.update(
                risk_score=prediction['risk_score'],
                risk_label=prediction.get('risk_label', '—'),
            )
    return patients, []


def _scoped_alerts(sid, patient_ids, limit=200):
    rows = (
        live_db.get_live_alerts(sid, limit=limit, patient_ids=patient_ids)
        if sid
        else live_db.get_alerts_from_db(limit=limit, patient_ids=patient_ids)
    )
    alerts = []
    for row in rows:
        details = row.get('details') if isinstance(row.get('details'), dict) else {}
        predictive = row['alert_type'] == 'predictive'
        confidence = row.get('confidence')
        if confidence is None:
            confidence = details.get('risk_score') if predictive else details.get('confidence')
        alerts.append({
            'id': row.get('id'),
            'patient_id': row['patient_id'],
            'alert_type': row['alert_type'],
            'type': row['alert_type'],
            'timestamp': row.get('timestamp', ''),
            'sim_date': row.get('timestamp', ''),
            'confidence': confidence,
            'risk_label': row.get('severity') if predictive else None,
            'top_factors': details.get('top_factors') or [],
            'session_id': row.get('session_id'),
            'tick': row.get('tick'),
        })
    return alerts


@app.route("/api/signup", methods=["POST"])
def api_signup():
    if not _check_rate_limit("signup"):
        return jsonify({"error": "Too many requests. Please wait a minute."}), 429
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON object"}), 400
    username = data.get('username')
    password = data.get('password')
    role = data.get('role', 'guardian')
    if role != 'guardian':
        return jsonify({'error': 'Signup creates guardian accounts only'}), 403
    if not isinstance(username, str) or not re.fullmatch(r'[A-Za-z0-9_.-]{3,64}', username):
        return jsonify({"error": "Username must be 3-64 characters (letters, numbers, _, ., -)"}), 400
    if not isinstance(password, str) or not (1 <= len(password) <= 128):
        return jsonify({"error": "Missing or invalid password"}), 400
    success = auth_db.create_user(username, password, role)
    if success:
        return jsonify({"message": "User created"})
    return jsonify({"error": "Username already exists or error occurred"}), 400


@app.route("/api/login", methods=["POST"])
def api_login():
    if not _check_rate_limit("login"):
        return jsonify({"error": "Too many login attempts. Please wait a minute."}), 429
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON object"}), 400
    username = data.get('username')
    password = data.get('password')
    if (
        not isinstance(username, str)
        or not isinstance(password, str)
        or not (1 <= len(username) <= 64)
        or not (1 <= len(password) <= 128)
    ):
        return jsonify({"error": "Invalid credentials"}), 401
    user = auth_db.verify_user(username, password)
    if user:
        session.clear()
        session['username'] = user['username']
        session['role'] = user['role']
        session['display_name'] = user.get('display_name')
        return jsonify({"message": "Logged in", "user": user})
    return jsonify({"error": "Invalid credentials"}), 401


@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"message": "Logged out"})


@app.route("/api/auth_status")
def api_auth_status():
    if 'username' in session:
        return jsonify({
            "logged_in": True,
            "username": session['username'],
            "display_name": session.get('display_name'),
            "role": session.get('role'),
            "patients": auth_db.get_guardian_patients(session['username']) if session.get('role') == 'guardian' else [],
        })
    return jsonify({"logged_in": False})


@app.route("/api/update_name", methods=["POST"])
def api_update_name():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON object"}), 400
    new_name = data.get('display_name')
    if not isinstance(new_name, str) or not (1 <= len(new_name.strip()) <= 64) or 'username' not in session:
        return jsonify({"error": "Invalid display name"}), 400
    new_name = new_name.strip()
    if auth_db.update_display_name(session['username'], new_name):
        session['display_name'] = new_name
        return jsonify({"message": "Name updated successfully"})
    return jsonify({"error": "Failed to update name"}), 500


@app.route("/api/assign_patient", methods=["POST"])
def api_assign_patient():
    if session.get('role') != 'admin':
        return jsonify({"error": "Unauthorized"}), 403
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Invalid JSON object"}), 400
    g_user = data.get('guardian_username')
    if not isinstance(g_user, str) or not (1 <= len(g_user) <= 64):
        return jsonify({"error": "Invalid guardian username"}), 400
    pid = data.get('patient_id')
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid patient ID"}), 400
    if auth_db.assign_patient(g_user, pid):
        return jsonify({"message": f"Patient {pid} assigned to {g_user}"})
    return jsonify({"error": "Failed to assign. Check if guardian exists."}), 400


@app.route("/api/guardians")
def api_guardians():
    if session.get('role') != 'admin':
        return jsonify({"error": "Unauthorized"}), 403
    return jsonify(auth_db.get_all_guardians())


def _load_html_file(filename: str) -> str:
    p = _path(filename)
    try:
        with open(p, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return f'<h2 style="font-family:sans-serif;padding:40px">{filename} not found in {BASE_DIR}</h2>'


@app.route("/landing")
def landing():
    return _load_html_file('hearth_landing.html'), 200, {'Content-Type': 'text/html; charset=utf-8'}


@app.route("/")
def index():
    return _load_html_file('hearth_dashboard.html'), 200, {'Content-Type': 'text/html; charset=utf-8'}


@app.route("/api/overview")
def api_overview():
    allowed_pids = _get_guardian_patients()
    sid, summary = _live_session(allowed_pids)
    patients, live_preds = _scoped_patients(sid, allowed_pids)
    if sid:
        day_summary = _compute_tick_stats_from_patients(patients, summary.get('total_ticks', 0))
        leaderboard = live_preds[:10]
    else:
        latest_date = max((row['sim_date'] for row in patients), default=None)
        day_summary = live_db.get_day_overview(latest_date, patient_ids=allowed_pids) if latest_date else None
        leaderboard = _filter_patients(list(_patient_cache_snap().values()), allowed_pids)
        if not leaderboard:
            leaderboard = _filter_patients(live_db.get_all_latest_predictions(), allowed_pids)
        leaderboard = sorted(leaderboard, key=lambda row: row.get('risk_score') or 0, reverse=True)[:10]
    return jsonify({
        'live_mode': bool(sid),
        'session_id': sid,
        'risk_threshold': RISK_LABEL_THRESHOLD,
        'patients': patients,
        'tick_stats': day_summary if sid else {},
        'day_summary': day_summary,
        'leaderboard': leaderboard,
        'recent_alerts': _scoped_alerts(sid, allowed_pids, limit=12),
        'system_health': _scoped_health(allowed_pids, sid, summary),
        'summary': summary,
    })


@app.route("/api/patients")
def api_patients():
    allowed_pids = _get_guardian_patients()
    sid = _latest_live_sid(allowed_pids)
    patients, _ = _scoped_patients(sid, allowed_pids)
    return jsonify(sorted(patients, key=lambda row: row.get('risk_score') if row.get('risk_score') is not None else -1.0, reverse=True))


@app.route("/api/patients/<int:pid>")
def api_patient_detail(pid):
    allowed_pids = _get_guardian_patients()
    if allowed_pids is not None and pid not in allowed_pids:
        return jsonify({}), 403

    sid = _latest_live_sid(allowed_pids)
    if sid:
        window = _safe(live_db.get_patient_window, sid, pid, 20, default=[])
        if window:
            preds = _safe(live_db.get_latest_predictions, sid, patient_ids=[pid], default=[])
            pred = next((p for p in preds if p["patient_id"] == pid), None)
            latest = window[-1]
            if pred and isinstance(pred.get("top_factors"), str):
                try:
                    pred["top_factors"] = json.loads(pred["top_factors"])
                except Exception:
                    pass
            ctx = _safe(api.compute_context_metrics_from_window, window[-WINDOW_DAYS:], default={}) or {}
            return jsonify({
                "patient_id": pid,
                "current_status": {
                    "status":         latest.get("status"),
                    "worst_status":   latest.get("worst_status") or latest.get("status"),
                    "sim_date":       latest.get("sim_date") or latest.get("tick_time"),
                    "avg_heart_rate": latest.get("heart_rate"),
                    "avg_systolic":   latest.get("systolic_bp"),
                    "avg_diastolic":  latest.get("diastolic_bp"),
                    "avg_temp":       latest.get("body_temp"),
                    "avg_spo2":       latest.get("spo2"),
                    "confidence":     latest.get("confidence"),
                    "total_readings": latest.get("total_readings"),
                    "critical_count": latest.get("critical_count"),
                },
                "latest_prediction": pred,
                "context_metrics":   ctx,
                "vitals_trend": {
                    "dates":       [r.get("sim_date") or r.get("tick_time", "") for r in window],
                    "heart_rate":  [r.get("heart_rate")   for r in window],
                    "systolic_bp": [r.get("systolic_bp")  for r in window],
                    "body_temp":   [r.get("body_temp")    for r in window],
                    "spo2":        [r.get("spo2")         for r in window],
                },
                "history": window,
            })

    detail = _safe(api.get_patient_detail, pid, default={})
    with _pred_lock:
        pred = _pred_cache.get(pid)
    if pred is None:
        stored = detail.get('predictions', [])
        pred = stored[0] if stored else None
    hist_ctx = _safe(api.compute_context_metrics_from_window, detail.get('history', [])[-WINDOW_DAYS:], default={}) or {}
    return jsonify({
        'patient_id':        pid,
        'current_status':    detail.get('current_status'),
        'latest_prediction': pred,
        'context_metrics':   hist_ctx,
        'vitals_trend':      detail.get('vitals_trend'),
        'history':           detail.get('history', []),
        'predictions':       detail.get('predictions', []),
        'critical_timeline': detail.get('critical_timeline', []),
    })


@app.route("/api/alerts")
def api_alerts():
    allowed_pids = _get_guardian_patients()
    sid = _latest_live_sid(allowed_pids)
    return jsonify(_scoped_alerts(sid, allowed_pids))


@app.route("/api/live")
def api_live():
    allowed_pids = _get_guardian_patients()
    sid, summary = _live_session(allowed_pids)
    if not sid:
        return jsonify({
            'session_id': None, 'summary': {}, 'predictions': [], 'tick_series': [],
            'tick_stats': {}, 'message': 'No live session found. Waiting for data...',
        })
    return jsonify({
        'session_id': sid,
        'summary': summary,
        'risk_threshold': RISK_LABEL_THRESHOLD,
        'predictions': live_db.get_latest_predictions(sid, limit=200, patient_ids=allowed_pids),
        'tick_series': live_db.get_tick_series(sid, n=40, patient_ids=allowed_pids),
        'tick_stats': live_db.get_latest_tick_stats(sid, patient_ids=allowed_pids),
    })


@app.route("/api/patient/<int:patient_id>")
def api_patient_search(patient_id):
    allowed_pids = _get_guardian_patients()
    if allowed_pids is not None and patient_id not in allowed_pids:
        return jsonify({"error": "Unauthorized to view this patient", "found": False}), 403
    try:
        sid = _latest_live_sid(allowed_pids)
        if not sid:
            return jsonify({"error": "No live session active", "found": False}), 404
        patient = live_db.search_live_patient(sid, patient_id)
        if not patient:
            return jsonify({"error": f"Patient {patient_id} not found in session", "found": False}), 404
        return jsonify({"found": True, "session_id": sid, "patient": patient})
    except Exception as exc:
        logger.exception("Failed to search live patient %s: %s", patient_id, exc)
        return jsonify({"error": "Internal server error", "found": False}), 500


_TRAINING_DISABLED_MESSAGE = (
    "Dashboard training is disabled. Stop Hearth, follow docs/training.md "
    "to train from the command line, then restart the launcher."
)


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    if session.get('role') != 'admin':
        return jsonify({"error": "Unauthorized"}), 403
    return jsonify({
        "error": _TRAINING_DISABLED_MESSAGE,
        "enabled": False, "training": False,
    }), 410


@app.route("/api/training_status")
def api_training_status():
    if session.get('role') != 'admin':
        return jsonify({'error': 'Unauthorized'}), 403
    return jsonify({
        "enabled": False, "training": False,
        "message": _TRAINING_DISABLED_MESSAGE,
    })


def _start_banner_and_browser(port: int, open_browser: bool, delay: float, suffix: str = ""):
    if open_browser:
        def _open():
            _time.sleep(delay)
            webbrowser.open(f"http://localhost:{port}/landing")
        threading.Thread(target=_open, daemon=True).start()
    print(f"\n{'='*55}")
    print(f"  Hearth AI — Web Dashboard{suffix}")
    print(f"{'='*55}")
    print(f"  URL  :  http://localhost:{port}")
    print("  Stop :  Ctrl+C")
    print(f"{'='*55}\n")


def run_gui(port: int = DASHBOARD_PORT, open_browser: bool = True):
    init_app(start_background=True)
    _start_banner_and_browser(port, open_browser, delay=1.4)
    host = os.environ.get("HEARTH_DASHBOARD_HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=False, use_reloader=False)


def run_gui_in_thread(port: int = DASHBOARD_PORT, open_browser: bool = True) -> threading.Thread:
    init_app(start_background=True)
    host = os.environ.get("HEARTH_DASHBOARD_HOST", "127.0.0.1")

    def _flask():
        app.run(host=host, port=port, debug=False, use_reloader=False)

    t = threading.Thread(target=_flask, daemon=True)
    t.start()
    _start_banner_and_browser(port, open_browser, delay=2.0, suffix=" (background)")
    return t


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Hearth AI Web Dashboard")
    parser.add_argument("--port",       type=int, default=DASHBOARD_PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    run_gui(port=args.port, open_browser=not args.no_browser)
