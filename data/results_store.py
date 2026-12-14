import atexit
import json
import queue
import sqlite3
import threading
from datetime import datetime
from typing import Optional

from paths import _data_path
from data.sensor_store import connect_db, ensure_sensor_db
from data import sensor_store

RESULTS_DB_PATH = _data_path("hearth_results.db")

_results_lock   = threading.Lock()
_tables_ensured = False

_write_queue: queue.Queue = queue.Queue(maxsize=10_000)
_writer_thread: Optional[threading.Thread] = None
_writer_lock = threading.Lock()


def _patient_filter(patient_ids, column="patient_id"):
    if patient_ids is None:
        return "", ()
    ids = tuple(sorted({int(pid) for pid in patient_ids}))
    if not ids:
        return " AND 0", ()
    return " AND " + column + " IN (" + ",".join("?" for _ in ids) + ")", ids


def _results_writer():
    while True:
        item = _write_queue.get()
        if item is None:
            _write_queue.task_done()
            break

        batch = [item]
        try:
            while True:
                batch.append(_write_queue.get_nowait())
        except queue.Empty:
            pass

        sentinel_found = False
        sql_items = []
        for entry in batch:
            if entry is None:
                sentinel_found = True
                _write_queue.task_done()
            else:
                sql_items.append(entry)

        if sql_items:
            try:
                with connect_db(RESULTS_DB_PATH, wal=True) as conn:
                    for sql, params in sql_items:
                        conn.execute(sql, params)
                    conn.commit()
            except Exception as e:
                print(f"[DATA LAYER] Write error: {e}")
            finally:
                for _ in sql_items:
                    _write_queue.task_done()

        if sentinel_found:
            break


def _ensure_writer_started():
    global _writer_thread
    if _writer_thread is not None and _writer_thread.is_alive():
        return
    with _writer_lock:
        if _writer_thread is None or not _writer_thread.is_alive():
            _writer_thread = threading.Thread(
                target=_results_writer, daemon=True, name="dl-writer"
            )
            _writer_thread.start()


def flush_results_writer(timeout: float = 5.0):
    global _writer_thread
    with _writer_lock:
        t = _writer_thread
    if t is None or not t.is_alive():
        return
    try:
        _write_queue.put(None, timeout=timeout)
        t.join(timeout=timeout)
    except Exception:
        pass


atexit.register(flush_results_writer)


def _enqueue_write(sql: str, params: tuple):
    _ensure_writer_started()
    try:
        _write_queue.put_nowait((sql, params))
    except queue.Full:
        print("[WARN] _write_queue is full, dropping DB write!")


def _ensure_tables():
    global _tables_ensured
    if _tables_ensured:
        return
    with _results_lock:
        if _tables_ensured:
            return
        _do_ensure_tables()
        _tables_ensured = True


def _do_ensure_tables():
    ensure_sensor_db(sensor_store.SENSOR_DB_PATH)

    with connect_db(RESULTS_DB_PATH, wal=True) as rc:
        rc.execute("""
            CREATE TABLE IF NOT EXISTS daily_summaries (
                id                INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id        INTEGER NOT NULL,
                sim_date          TEXT    NOT NULL,
                avg_heart_rate    REAL,
                avg_systolic      REAL,
                avg_diastolic     REAL,
                avg_temp          REAL,
                avg_spo2          REAL,
                dominant_activity INTEGER,
                status            TEXT,
                confidence        REAL,
                max_heart_rate    REAL,
                max_systolic      REAL,
                max_temp          REAL,
                min_spo2          REAL,
                activity_ratio    REAL,
                worst_status      TEXT,
                critical_count    INTEGER DEFAULT 0,
                total_readings    INTEGER DEFAULT 0,
                avg_confidence    REAL,
                low_confidence_count INTEGER DEFAULT 0,
                UNIQUE(patient_id, sim_date)
            )
        """)
        rc.execute(
            "CREATE INDEX IF NOT EXISTS idx_summary_date_patient "
            "ON daily_summaries(sim_date, patient_id)"
        )

        existing_ds = {
            r[1] for r in rc.execute("PRAGMA table_info(daily_summaries)").fetchall()
        }
        if "low_confidence_count" not in existing_ds:
            rc.execute(
                "ALTER TABLE daily_summaries ADD COLUMN low_confidence_count INTEGER DEFAULT 0"
            )

        rc.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL,
                patient_id  INTEGER NOT NULL,
                sim_date    TEXT,
                risk_label  TEXT    NOT NULL,
                risk_score  REAL    NOT NULL,
                top_factors TEXT,
                window_days INTEGER DEFAULT 7
            )
        """)
        rc.execute(
            "CREATE INDEX IF NOT EXISTS idx_pred_patient ON predictions(patient_id)"
        )
        rc.execute(
            "CREATE INDEX IF NOT EXISTS idx_pred_patient_ts "
            "ON predictions(patient_id, timestamp DESC)"
        )

        rc.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp   TEXT    NOT NULL,
                patient_id  INTEGER NOT NULL,
                alert_type  TEXT    NOT NULL,
                severity    TEXT,
                details     TEXT
            )
        """)
        rc.execute(
            "CREATE INDEX IF NOT EXISTS idx_alerts_patient "
            "ON alerts(patient_id, timestamp DESC)"
        )

        rc.commit()


def reset_results_state(results_db_path: Optional[str] = None):
    global RESULTS_DB_PATH, _tables_ensured
    flush_results_writer()
    with _results_lock:
        if results_db_path is not None:
            RESULTS_DB_PATH = results_db_path
        _tables_ensured = False


def get_rolling_window(patient_id, days=7, before_date=None):
    _ensure_tables()
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        if before_date is not None:
            rows = conn.execute(
                """
                SELECT * FROM daily_summaries
                WHERE patient_id = ? AND sim_date < ?
                ORDER BY sim_date DESC LIMIT ?
                """,
                (patient_id, before_date, days),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM daily_summaries
                WHERE patient_id = ?
                ORDER BY sim_date DESC LIMIT ?
                """,
                (patient_id, days),
            ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_all_result_patient_ids():
    _ensure_tables()
    with connect_db(RESULTS_DB_PATH) as conn:
        rows = conn.execute(
            "SELECT DISTINCT patient_id FROM daily_summaries"
        ).fetchall()
    return [r[0] for r in rows]


# Backward-compatible alias
get_all_patient_ids_in_db2 = get_all_result_patient_ids


def get_patient_history(patient_id, days=30):
    _ensure_tables()
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        rows = conn.execute(
            """
            SELECT * FROM daily_summaries
            WHERE patient_id = ?
            ORDER BY sim_date DESC LIMIT ?
            """,
            (patient_id, days),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_all_patients_latest():
    _ensure_tables()
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        rows = conn.execute(
            """
            SELECT ds.* FROM daily_summaries ds
            INNER JOIN (
                SELECT patient_id, MAX(sim_date) AS max_date
                FROM daily_summaries GROUP BY patient_id
            ) latest ON ds.patient_id = latest.patient_id
                     AND ds.sim_date = latest.max_date
            ORDER BY ds.patient_id
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_day_overview(sim_date, patient_ids=None):
    _ensure_tables()
    scope, ids = _patient_filter(patient_ids)
    with connect_db(RESULTS_DB_PATH) as conn:
        row = conn.execute(
            "SELECT COUNT(DISTINCT patient_id), "
            "SUM(CASE WHEN worst_status='Healthy' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN worst_status='Unhealthy' THEN 1 ELSE 0 END), "
            "SUM(CASE WHEN worst_status='Critical' THEN 1 ELSE 0 END) "
            "FROM daily_summaries WHERE sim_date=?" + scope,
            (sim_date, *ids),
        ).fetchone()
    if not row or not row[0]:
        return None
    return {
        "sim_date": sim_date,
        "total_patients": row[0],
        "healthy_count": row[1] or 0,
        "unhealthy_count": row[2] or 0,
        "critical_count": row[3] or 0,
    }


def get_critical_timeline(patient_id, days=30):
    _ensure_tables()
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        rows = conn.execute(
            """
            SELECT sim_date, critical_count, total_readings
            FROM daily_summaries
            WHERE patient_id = ?
            ORDER BY sim_date DESC LIMIT ?
            """,
            (patient_id, days),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_predictions_for_patient(patient_id, limit=10):
    _ensure_tables()
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        rows = conn.execute(
            """
            SELECT * FROM predictions
            WHERE patient_id = ?
            ORDER BY id DESC LIMIT ?
            """,
            (patient_id, limit),
        ).fetchall()

    results = []
    for r in rows:
        d = dict(r)
        if d.get("top_factors"):
            try:
                d["top_factors"] = json.loads(d["top_factors"])
            except (json.JSONDecodeError, TypeError):
                pass
        results.append(d)
    return results


def get_all_latest_predictions(limit=None):
    _ensure_tables()
    query = """
        SELECT p.* FROM predictions p
        INNER JOIN (
            SELECT patient_id, MAX(id) AS max_id
            FROM predictions GROUP BY patient_id
        ) latest ON p.id = latest.max_id
        ORDER BY p.risk_score DESC
    """
    params = []
    if limit is not None:
        query += " LIMIT ?"
        params.append(int(limit))
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        rows = conn.execute(query, params).fetchall()

    results = []
    for r in rows:
        d = dict(r)
        if d.get("top_factors"):
            try:
                d["top_factors"] = json.loads(d["top_factors"])
            except (json.JSONDecodeError, TypeError):
                pass
        results.append(d)
    return results


def get_bulk_rolling_windows(patient_ids, days=7, before_date=None):
    _ensure_tables()
    if not patient_ids:
        return {}
    placeholders = ",".join("?" * len(patient_ids))
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        if before_date is not None:
            rows = conn.execute(
                f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY patient_id ORDER BY sim_date DESC
                           ) AS _rn
                    FROM daily_summaries
                    WHERE patient_id IN ({placeholders})
                      AND sim_date < ?
                ) sub
                WHERE _rn <= ?
                ORDER BY patient_id ASC, sim_date ASC
                """,
                (*patient_ids, before_date, days),
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT * FROM (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY patient_id ORDER BY sim_date DESC
                           ) AS _rn
                    FROM daily_summaries
                    WHERE patient_id IN ({placeholders})
                ) sub
                WHERE _rn <= ?
                ORDER BY patient_id ASC, sim_date ASC
                """,
                (*patient_ids, days),
            ).fetchall()

    result = {}
    for row in rows:
        d = dict(row)
        d.pop("_rn", None)
        pid = d["patient_id"]
        result.setdefault(pid, []).append(d)
    return result


def store_alert(patient_id, alert_type, severity=None, details=None):
    _ensure_tables()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    details_str = (
        json.dumps(details) if details and not isinstance(details, str) else details
    )
    _enqueue_write(
        "INSERT INTO alerts (timestamp, patient_id, alert_type, severity, details) "
        "VALUES (?, ?, ?, ?, ?)",
        (ts, patient_id, alert_type, severity, details_str),
    )


def get_alerts_from_db(limit=100, alert_type=None, patient_ids=None):
    _ensure_tables()
    scope, ids = _patient_filter(patient_ids)
    sql = "SELECT * FROM alerts WHERE 1=1"
    params = ()
    if alert_type:
        sql += " AND alert_type=?"
        params = (alert_type,)
    with connect_db(RESULTS_DB_PATH, sqlite3.Row) as conn:
        rows = conn.execute(
            sql + scope + " ORDER BY id DESC LIMIT ?", (*params, *ids, limit)
        ).fetchall()
    results = [dict(row) for row in rows]
    for row in results:
        if row.get("details"):
            try:
                row["details"] = json.loads(row["details"])
            except (json.JSONDecodeError, TypeError):
                pass
    return results


def get_history_counts(patient_ids=None):
    _ensure_tables()
    scope, ids = _patient_filter(patient_ids)
    with connect_db(RESULTS_DB_PATH) as conn:
        row = conn.execute(
            "SELECT COUNT(DISTINCT patient_id), COUNT(DISTINCT sim_date) "
            "FROM daily_summaries WHERE 1=1" + scope,
            ids,
        ).fetchone()
    return {"total_patients": row[0], "days_processed": row[1]}
