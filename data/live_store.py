import json
import os
import sqlite3
import threading
from typing import List, Optional, Sequence

from config import RISK_LABEL_THRESHOLD
from paths import _data_path
from data.results_store import _patient_filter

LIVE_DB_PATH = _data_path("hearth_live.db")
_live_lock = threading.Lock()
_live_initted = False
_live_local = threading.local()
_live_conns_lock = threading.Lock()
_live_conns: List["_LocalConnection"] = []


class _LocalConnection:
    def __init__(self, db_path: str):
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(db_path, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._db_path = db_path
        with _live_conns_lock:
            _live_conns.append(self)

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def close(self):
        # Thread-local connection stays open for reuse; call close_real() to dispose.
        pass

    def close_real(self):
        try:
            self._conn.close()
        except Exception:
            pass


def _live_conn() -> _LocalConnection:
    conn = getattr(_live_local, "conn", None)
    if conn is None or conn._db_path != LIVE_DB_PATH:
        if conn is not None:
            conn.close_real()
        conn = _LocalConnection(LIVE_DB_PATH)
        _live_local.conn = conn
    return conn


def reset_live_connections(live_db_path: Optional[str] = None):
    global LIVE_DB_PATH, _live_initted
    with _live_lock:
        if live_db_path is not None:
            LIVE_DB_PATH = live_db_path
        _live_initted = False
    with _live_conns_lock:
        for conn in _live_conns:
            conn.close_real()
        _live_conns.clear()
    if hasattr(_live_local, "conn"):
        delattr(_live_local, "conn")


def normalize_summary_row(row: dict) -> dict:
    """Expose daily_summaries-compatible aliases on live_tick_results rows."""
    d = dict(row)
    d["worst_status"] = d.get("worst_status") or d.get("status")
    d.setdefault("avg_heart_rate", d.get("heart_rate"))
    d.setdefault("avg_systolic", d.get("systolic_bp"))
    d.setdefault("avg_diastolic", d.get("diastolic_bp"))
    d.setdefault("avg_temp", d.get("body_temp"))
    d.setdefault("avg_spo2", d.get("spo2"))
    d.setdefault("dominant_activity", d.get("activity"))
    if d.get("avg_confidence") is None:
        d["avg_confidence"] = d.get("confidence")
    return d


def init_live_db():
    global _live_initted
    with _live_lock:
        if _live_initted:
            return
        conn = _live_conn()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=30000")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS live_tick_results (
                    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id           TEXT    NOT NULL,
                    tick                 INTEGER NOT NULL,
                    tick_time            TEXT    NOT NULL,
                    sim_date             TEXT,
                    patient_id           INTEGER NOT NULL,
                    status               TEXT,
                    worst_status         TEXT,
                    confidence           REAL,
                    avg_confidence       REAL,
                    heart_rate           REAL,
                    systolic_bp          REAL,
                    diastolic_bp         REAL,
                    body_temp            REAL,
                    spo2                 REAL,
                    activity             INTEGER,
                    max_heart_rate       REAL,
                    max_systolic         REAL,
                    max_temp             REAL,
                    min_spo2             REAL,
                    activity_ratio       REAL,
                    critical_count       INTEGER DEFAULT 0,
                    unhealthy_count      INTEGER DEFAULT 0,
                    total_readings       INTEGER DEFAULT 1,
                    low_confidence_count INTEGER DEFAULT 0,
                    attention_weights    TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_ltr_sess_pid_tick
                    ON live_tick_results(session_id, patient_id, tick);
                CREATE INDEX IF NOT EXISTS idx_ltr_sess_tick
                    ON live_tick_results(session_id, tick DESC);

                CREATE TABLE IF NOT EXISTS live_predictions (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id       TEXT    NOT NULL,
                    computed_at_tick INTEGER NOT NULL,
                    computed_at_time TEXT    NOT NULL,
                    patient_id       INTEGER NOT NULL,
                    risk_label       TEXT,
                    risk_score       REAL,
                    top_factors      TEXT,
                    model            TEXT,
                    window_ticks     INTEGER DEFAULT 7,
                    UNIQUE(session_id, computed_at_tick, patient_id)
                        ON CONFLICT REPLACE
                );
                CREATE INDEX IF NOT EXISTS idx_lp_sess_pid
                    ON live_predictions(session_id, patient_id);
                CREATE INDEX IF NOT EXISTS idx_lp_sess_pid_tick
                    ON live_predictions(session_id, patient_id, computed_at_tick DESC);

                CREATE TABLE IF NOT EXISTS live_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    patient_id INTEGER NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT,
                    confidence REAL,
                    details TEXT,
                    UNIQUE(session_id, tick, patient_id, alert_type)
                );
                CREATE INDEX IF NOT EXISTS idx_live_alert_session_patient
                    ON live_alerts(session_id, patient_id, id DESC);
                CREATE INDEX IF NOT EXISTS idx_live_alert_sess_id
                    ON live_alerts(session_id, id DESC);
            """)

            # Safe schema migrations using PRAGMA table_info instead of swallowing OperationalError
            existing_ltr = {
                r[1] for r in conn.execute("PRAGMA table_info(live_tick_results)").fetchall()
            }
            _ltr_migrations = [
                ("sim_date",             "TEXT"),
                ("worst_status",         "TEXT"),
                ("avg_confidence",       "REAL"),
                ("max_heart_rate",       "REAL"),
                ("max_systolic",         "REAL"),
                ("max_temp",             "REAL"),
                ("min_spo2",             "REAL"),
                ("activity_ratio",       "REAL"),
                ("critical_count",       "INTEGER DEFAULT 0"),
                ("unhealthy_count",      "INTEGER DEFAULT 0"),
                ("total_readings",       "INTEGER DEFAULT 1"),
                ("low_confidence_count", "INTEGER DEFAULT 0"),
            ]
            for col_name, col_type in _ltr_migrations:
                if col_name not in existing_ltr:
                    conn.execute(
                        f"ALTER TABLE live_tick_results ADD COLUMN {col_name} {col_type}"
                    )

            existing_lp = {
                r[1] for r in conn.execute("PRAGMA table_info(live_predictions)").fetchall()
            }
            if "model" not in existing_lp:
                conn.execute("ALTER TABLE live_predictions ADD COLUMN model TEXT")

            conn.commit()
        except Exception:
            conn.rollback()
            raise
        _live_initted = True


def store_tick_results(session_id: str, tick: int, tick_time: str, patient_results: list):
    init_live_db()
    rows = []
    for r in patient_results:
        status = r.get("status")
        total_readings = r.get("total_readings", 1)
        crit_cnt = r.get("critical_count")
        if crit_cnt is None:
            crit_cnt = 1 if status == "Critical" else 0
        unh_cnt = r.get("unhealthy_count")
        if unh_cnt is None:
            unh_cnt = 1 if status == "Unhealthy" else 0
        hr = r.get("heart_rate")
        sbp = r.get("systolic_bp")
        temp = r.get("body_temp")
        spo2 = r.get("spo2")
        act = r.get("activity")
        act_ratio = r.get("activity_ratio")
        if act_ratio is None and act is not None:
            try:
                act_ratio = 1.0 if float(act) >= 3 else 0.0
            except (TypeError, ValueError):
                act_ratio = 0.0
        rows.append((
            session_id, tick, tick_time,
            r.get("sim_date") or tick_time[:10],
            r["patient_id"],
            status,
            r.get("worst_status") or status,
            r.get("confidence"),
            r.get("avg_confidence") if r.get("avg_confidence") is not None else r.get("confidence"),
            hr, sbp, r.get("diastolic_bp"), temp, spo2, act,
            r.get("max_heart_rate") if r.get("max_heart_rate") is not None else hr,
            r.get("max_systolic")   if r.get("max_systolic")   is not None else sbp,
            r.get("max_temp")       if r.get("max_temp")       is not None else temp,
            r.get("min_spo2")       if r.get("min_spo2")       is not None else spo2,
            act_ratio,
            crit_cnt,
            unh_cnt,
            total_readings,
            r.get("low_confidence_count", 0),
            json.dumps(r.get("attention")) if r.get("attention") else None,
        ))
    conn = _live_conn()
    try:
        conn.executemany(
            "INSERT INTO live_tick_results "
            "(session_id, tick, tick_time, sim_date, patient_id, status, worst_status, "
            "confidence, avg_confidence, heart_rate, systolic_bp, diastolic_bp, body_temp, "
            "spo2, activity, max_heart_rate, max_systolic, max_temp, min_spo2, "
            "activity_ratio, critical_count, unhealthy_count, total_readings, "
            "low_confidence_count, attention_weights) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def get_patient_window(session_id: str, patient_id: int, limit: int = 7) -> list:
    init_live_db()
    conn = _live_conn()
    rows = conn.execute(
        "SELECT * FROM live_tick_results "
        "WHERE session_id=? AND patient_id=? "
        "ORDER BY tick DESC LIMIT ?",
        (session_id, patient_id, limit),
    ).fetchall()
    return [normalize_summary_row(dict(r)) for r in reversed(rows)]


def store_live_predictions(
    session_id: str, tick: int, tick_time: str, predictions: Sequence[tuple]
):
    """Batch-insert (patient_id, result_dict) tuples in a single transaction."""
    if not predictions:
        return
    init_live_db()
    rows = [
        (
            session_id, tick, tick_time, int(pid),
            res.get("risk_label"), res.get("risk_score"),
            json.dumps(res.get("top_factors", [])),
            res.get("model"),
            res.get("window_days", 7),
        )
        for pid, res in predictions
    ]
    conn = _live_conn()
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO live_predictions "
            "(session_id, computed_at_tick, computed_at_time, patient_id, "
            "risk_label, risk_score, top_factors, model, window_ticks) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def store_live_prediction(
    session_id: str, tick: int, tick_time: str, patient_id: int, result: dict
):
    store_live_predictions(session_id, tick, tick_time, [(patient_id, result)])


def _read_live(
    sql, params=(), patient_ids=None, *, column="patient_id", suffix="", suffix_params=()
):
    init_live_db()
    scope, ids = _patient_filter(patient_ids, column)
    conn = _live_conn()
    return conn.execute(
        sql + scope + suffix, (*params, *ids, *suffix_params)
    ).fetchall()


def get_latest_predictions(
    session_id: str, limit: Optional[int] = None, patient_ids=None
) -> list:
    rows = _read_live(
        "SELECT lp.* FROM live_predictions lp INNER JOIN ("
        "SELECT patient_id, MAX(computed_at_tick) AS max_tick FROM live_predictions "
        "WHERE session_id=? GROUP BY patient_id) m "
        "ON lp.patient_id=m.patient_id AND lp.computed_at_tick=m.max_tick "
        "WHERE lp.session_id=?",
        (session_id, session_id),
        patient_ids,
        column="lp.patient_id",
        suffix=" ORDER BY lp.risk_score DESC",
    )
    results = [dict(row) for row in rows]
    return results[:limit] if limit is not None else results


def get_latest_patient_states(session_id: str, patient_ids=None) -> list:
    rows = _read_live(
        "SELECT t.* FROM live_tick_results t INNER JOIN ("
        "SELECT patient_id, MAX(tick) AS max_tick FROM live_tick_results "
        "WHERE session_id=? GROUP BY patient_id) m "
        "ON t.patient_id=m.patient_id AND t.tick=m.max_tick "
        "WHERE t.session_id=?",
        (session_id, session_id),
        patient_ids,
        column="t.patient_id",
        suffix=" ORDER BY t.patient_id",
    )
    return [dict(row) for row in rows]


def get_latest_tick_stats(session_id: str, patient_ids=None) -> dict:
    latest_tick = _read_live(
        "SELECT COALESCE(MAX(tick),0) FROM live_tick_results WHERE session_id=?",
        (session_id,),
        patient_ids,
    )[0][0]
    if not latest_tick:
        return {}
    patients = [
        dict(row)
        for row in _read_live(
            "SELECT * FROM live_tick_results WHERE session_id=? AND tick=?",
            (session_id, latest_tick),
            patient_ids,
        )
    ]

    def average(key):
        values = [p[key] for p in patients if p.get(key) is not None]
        return round(sum(values) / len(values), 2) if values else None

    counts = {}
    for patient in patients:
        status = patient.get("status") or "Unknown"
        counts[status] = counts.get(status, 0) + 1
    return {
        "tick": latest_tick,
        "patient_count": len(patients),
        "status_counts": counts,
        "avg_heart_rate": average("heart_rate"),
        "avg_systolic": average("systolic_bp"),
        "avg_diastolic": average("diastolic_bp"),
        "avg_temp": average("body_temp"),
        "avg_spo2": average("spo2"),
    }


def get_tick_series(session_id: str, n: int = 40, patient_ids=None) -> list:
    rows = _read_live(
        "SELECT tick, tick_time, status, COUNT(*) AS cnt FROM live_tick_results WHERE session_id=?",
        (session_id,),
        patient_ids,
        suffix=" GROUP BY tick, status ORDER BY tick DESC LIMIT ?",
        suffix_params=(n * 6,),
    )
    ticks = {}
    for row in rows:
        tick = row["tick"]
        if tick not in ticks:
            ticks[tick] = {
                "tick": tick,
                "tick_time": row["tick_time"],
                "Healthy": 0,
                "Unhealthy": 0,
                "Critical": 0,
            }
        if row["status"] in ticks[tick]:
            ticks[tick][row["status"]] = row["cnt"]
    return sorted(ticks.values(), key=lambda row: row["tick"])[-n:]


def get_latest_session(patient_ids=None) -> Optional[str]:
    rows = _read_live(
        "SELECT session_id FROM live_tick_results WHERE 1=1",
        patient_ids=patient_ids,
        suffix=" ORDER BY id DESC LIMIT 1",
    )
    return rows[0][0] if rows else None


def get_session_summary(session_id: str, patient_ids=None) -> dict:
    totals = _read_live(
        "SELECT COALESCE(MAX(tick),0), COUNT(DISTINCT patient_id) "
        "FROM live_tick_results WHERE session_id=?",
        (session_id,),
        patient_ids,
    )[0]
    statuses = _read_live(
        "SELECT status, COUNT(*) FROM live_tick_results WHERE session_id=?",
        (session_id,),
        patient_ids,
        suffix=" GROUP BY status",
    )
    high_risk = _read_live(
        "SELECT COUNT(DISTINCT lp.patient_id) FROM live_predictions lp INNER JOIN ("
        "SELECT patient_id, MAX(computed_at_tick) AS max_tick FROM live_predictions "
        "WHERE session_id=? GROUP BY patient_id) m "
        "ON lp.patient_id=m.patient_id AND lp.computed_at_tick=m.max_tick "
        "WHERE lp.session_id=? AND (lp.risk_label='HIGH RISK' OR lp.risk_score>=?)",
        (session_id, session_id, RISK_LABEL_THRESHOLD),
        patient_ids,
        column="lp.patient_id",
    )[0][0]
    return {
        "session_id": session_id,
        "total_ticks": totals[0],
        "total_patients": totals[1],
        "status_counts": {row[0]: row[1] for row in statuses},
        "high_risk_patients": high_risk,
    }


def search_live_patient(
    session_id: str, patient_id: int, limit: int = 120
) -> Optional[dict]:
    init_live_db()
    conn = _live_conn()
    latest = conn.execute(
        """
        SELECT * FROM live_tick_results
        WHERE session_id=? AND patient_id=?
        ORDER BY tick DESC LIMIT 1
        """,
        (session_id, patient_id),
    ).fetchone()
    if not latest:
        return None

    history = conn.execute(
        """
        SELECT tick, tick_time, sim_date, status, worst_status, confidence, avg_confidence,
               heart_rate, systolic_bp, diastolic_bp, body_temp, spo2, activity,
               max_heart_rate, max_systolic, max_temp, min_spo2, activity_ratio,
               critical_count, unhealthy_count, total_readings
        FROM live_tick_results
        WHERE session_id=? AND patient_id=?
        ORDER BY tick DESC LIMIT ?
        """,
        (session_id, patient_id, int(limit)),
    ).fetchall()

    prediction = conn.execute(
        """
        SELECT * FROM live_predictions
        WHERE session_id=? AND patient_id=?
        ORDER BY computed_at_tick DESC LIMIT 1
        """,
        (session_id, patient_id),
    ).fetchone()

    result = dict(latest)
    if result.get("attention_weights"):
        try:
            result["attention"] = json.loads(result["attention_weights"])
        except (json.JSONDecodeError, TypeError):
            result["attention"] = None
    else:
        result["attention"] = None
    result["history"] = [dict(r) for r in reversed(history)]
    if prediction:
        pred = dict(prediction)
        try:
            pred["top_factors"] = json.loads(pred.get("top_factors", "[]"))
        except (json.JSONDecodeError, TypeError):
            pred["top_factors"] = []
        result["prediction"] = pred
    else:
        result["prediction"] = None
    return result


def store_live_alerts(rows: Sequence[tuple]):
    """Batch-insert (session_id, tick, tick_time, patient_id, alert_type, severity, confidence, details) tuples."""
    if not rows:
        return
    init_live_db()
    prepared = [
        (
            r[0], r[1], r[2], r[3], r[4], r[5], r[6],
            json.dumps(r[7] or {}) if not isinstance(r[7], str) else r[7],
        )
        for r in rows
    ]
    conn = _live_conn()
    try:
        conn.executemany(
            "INSERT OR IGNORE INTO live_alerts "
            "(session_id, tick, timestamp, patient_id, alert_type, severity, confidence, details) "
            "VALUES (?,?,?,?,?,?,?,?)",
            prepared,
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def store_live_alert(
    session_id, tick, tick_time, patient_id, alert_type, severity,
    confidence=None, details=None,
):
    store_live_alerts([(
        session_id, tick, tick_time, patient_id, alert_type, severity, confidence, details
    )])


def get_live_alerts(session_id, limit=200, patient_ids=None):
    rows = _read_live(
        "SELECT * FROM live_alerts WHERE session_id=?",
        (session_id,),
        patient_ids,
        suffix=" ORDER BY id DESC LIMIT ?",
        suffix_params=(limit,),
    )
    results = [dict(row) for row in rows]
    for row in results:
        row["details"] = json.loads(row["details"] or "{}")
    return results
