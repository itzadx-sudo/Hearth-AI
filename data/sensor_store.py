import os
import sqlite3
from contextlib import contextmanager
from typing import Iterator, List, Optional, Sequence, Tuple

from paths import _data_path

SENSOR_DB_PATH = os.environ.get("HEARTH_SENSOR_DB") or _data_path("hearth_sensor.db")


@contextmanager
def connect_db(path: str, row_factory=None, wal: bool = False):
    conn = sqlite3.connect(path, timeout=30)
    conn.execute("PRAGMA busy_timeout=30000")
    if wal:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    if row_factory is not None:
        conn.row_factory = row_factory
    try:
        yield conn
    finally:
        conn.close()


def ensure_sensor_db(path: Optional[str] = None):
    target = path or SENSOR_DB_PATH
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with connect_db(target, wal=True) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sensor_data (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id   INTEGER NOT NULL,
                timestamp    TEXT    NOT NULL,
                sim_date     TEXT    NOT NULL,
                heart_rate   REAL,
                systolic_bp  REAL,
                diastolic_bp REAL,
                body_temp    REAL,
                spo2         REAL,
                activity     INTEGER
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sensor_sim_date "
            "ON sensor_data(sim_date)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_sensor_patient_id "
            "ON sensor_data(patient_id)"
        )
        conn.commit()


def bulk_write_sensor_rows(
    db_path: str,
    row_batches: Iterator[Sequence[tuple]],
    overwrite: bool = True,
) -> int:
    ensure_sensor_db(db_path)
    total = 0
    insert_sql = (
        "INSERT INTO sensor_data "
        "(patient_id, timestamp, sim_date, heart_rate, systolic_bp, "
        "diastolic_bp, body_temp, spo2, activity) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
    )
    with connect_db(db_path, wal=True) as conn:
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-65536")
        try:
            if overwrite:
                conn.execute("DELETE FROM sensor_data")
            for rows in row_batches:
                if not rows:
                    continue
                conn.executemany(insert_sql, rows)
                total += len(rows)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    return total


def get_dates_available(db_path: Optional[str] = None) -> List[str]:
    target = db_path or SENSOR_DB_PATH
    ensure_sensor_db(target)
    with connect_db(target) as conn:
        rows = conn.execute(
            "SELECT DISTINCT sim_date FROM sensor_data ORDER BY sim_date ASC"
        ).fetchall()
    return [r[0] for r in rows]


def get_readings_for_date(
    sim_date: str, chunk_size: int = 1000, db_path: Optional[str] = None
) -> List[dict]:
    target = db_path or SENSOR_DB_PATH
    ensure_sensor_db(target)
    with connect_db(target, row_factory=sqlite3.Row) as conn:
        cursor = conn.execute(
            "SELECT patient_id, timestamp, heart_rate, systolic_bp, diastolic_bp, "
            "body_temp, spo2, activity "
            "FROM sensor_data WHERE sim_date = ?",
            (sim_date,),
        )
        results: List[dict] = []
        while True:
            batch = cursor.fetchmany(chunk_size)
            if not batch:
                break
            results.extend(dict(r) for r in batch)
        return results


def iter_sensor_patient_chunks(
    db_path: Optional[str] = None,
    chunk_size: int = 25,
    max_patients: Optional[int] = None,
) -> Tuple[List[int], Iterator[List[tuple]]]:
    target = db_path or SENSOR_DB_PATH
    ensure_sensor_db(target)
    with connect_db(target) as conn:
        patient_ids = [
            int(r[0])
            for r in conn.execute(
                "SELECT DISTINCT patient_id FROM sensor_data ORDER BY patient_id ASC"
            ).fetchall()
        ]
    if max_patients is not None and max_patients > 0:
        patient_ids = patient_ids[:max_patients]

    def _gen() -> Iterator[List[tuple]]:
        with connect_db(target) as conn:
            for start in range(0, len(patient_ids), chunk_size):
                chunk_pids = patient_ids[start:start + chunk_size]
                placeholders = ",".join("?" for _ in chunk_pids)
                rows = conn.execute(
                    f"SELECT patient_id, sim_date, heart_rate, systolic_bp, "
                    f"diastolic_bp, body_temp, spo2, activity "
                    f"FROM sensor_data "
                    f"WHERE patient_id IN ({placeholders})",
                    chunk_pids,
                ).fetchall()
                if rows:
                    yield rows

    return patient_ids, _gen()
