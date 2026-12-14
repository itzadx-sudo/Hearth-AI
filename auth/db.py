import contextlib
import hashlib
import hmac
import logging
import os
import sqlite3
from typing import Optional

from werkzeug.security import check_password_hash, generate_password_hash

from paths import _data_path

logger = logging.getLogger(__name__)

DB_PATH = _data_path('user.db')


def refresh_db_path(db_path: Optional[str] = None) -> str:
    global DB_PATH
    DB_PATH = db_path or _data_path('user.db')
    return DB_PATH


def _connect():
    parent = os.path.dirname(DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=30000")
    return conn


def init_db():
    with contextlib.closing(_connect()) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'guardian'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS guardian_patients (
                guardian_username TEXT NOT NULL,
                patient_id INTEGER NOT NULL,
                PRIMARY KEY (guardian_username, patient_id),
                FOREIGN KEY (guardian_username) REFERENCES users(username) ON DELETE CASCADE
            )
        """)
        existing_cols = {
            r[1] for r in cur.execute("PRAGMA table_info(users)").fetchall()
        }
        if "display_name" not in existing_cols:
            cur.execute("ALTER TABLE users ADD COLUMN display_name TEXT")
        conn.commit()


def _hash_password(password: str) -> str:
    return generate_password_hash(password)


def _is_legacy_sha256(stored_hash: str) -> bool:
    return len(stored_hash) == 64 and all(c in "0123456789abcdef" for c in stored_hash)


def create_user(username: str, password: str, role: str = 'guardian') -> bool:
    try:
        with contextlib.closing(_connect()) as conn:
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                (username, _hash_password(password), role),
            )
            conn.commit()
            return True
    except sqlite3.IntegrityError:
        return False
    except Exception as e:
        logger.error("create_user failed: %s", e)
        return False


def verify_user(username: str, password: str) -> Optional[dict]:
    if not isinstance(username, str) or not isinstance(password, str):
        return None
    try:
        with contextlib.closing(_connect()) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("SELECT * FROM users WHERE username = ?", (username,))
            row = cur.fetchone()
            if not row:
                return None

            stored = row['password_hash']
            matched = False
            needs_upgrade = False
            if _is_legacy_sha256(stored):
                legacy = hashlib.sha256(password.encode('utf-8')).hexdigest()
                matched = hmac.compare_digest(stored, legacy)
                needs_upgrade = matched
            else:
                matched = check_password_hash(stored, password)

            if matched:
                if needs_upgrade:
                    cur.execute(
                        "UPDATE users SET password_hash = ? WHERE username = ?",
                        (_hash_password(password), username),
                    )
                    conn.commit()
                disp = row['display_name'] if 'display_name' in row.keys() else None
                return {"username": row['username'], "role": row['role'], "display_name": disp}
    except Exception as e:
        logger.error("verify_user failed: %s", e)
    return None


def assign_patient(guardian_username: str, patient_id: int) -> bool:
    try:
        with contextlib.closing(_connect()) as conn:
            cur = conn.cursor()
            cur.execute("SELECT role FROM users WHERE username = ?", (guardian_username,))
            row = cur.fetchone()
            if not row or row[0] != 'guardian':
                return False

            cur.execute(
                "INSERT OR IGNORE INTO guardian_patients (guardian_username, patient_id) VALUES (?, ?)",
                (guardian_username, patient_id),
            )
            conn.commit()
            return True
    except Exception as e:
        logger.error("assign_patient failed: %s", e)
        return False


def get_guardian_patients(guardian_username: str) -> list:
    try:
        with contextlib.closing(_connect()) as conn:
            cur = conn.cursor()
            cur.execute(
                "SELECT patient_id FROM guardian_patients WHERE guardian_username = ?",
                (guardian_username,),
            )
            return [r[0] for r in cur.fetchall()]
    except Exception as e:
        logger.error("get_guardian_patients failed: %s", e)
        return []


def get_all_guardians() -> list:
    try:
        with contextlib.closing(_connect()) as conn:
            cur = conn.cursor()
            cur.execute("SELECT username FROM users WHERE role = 'guardian'")
            return [r[0] for r in cur.fetchall()]
    except Exception as e:
        logger.error("get_all_guardians failed: %s", e)
        return []


def update_display_name(username: str, display_name: str) -> bool:
    try:
        with contextlib.closing(_connect()) as conn:
            cur = conn.cursor()
            cur.execute(
                "UPDATE users SET display_name = ? WHERE username = ?",
                (display_name, username),
            )
            conn.commit()
            return True
    except Exception as e:
        logger.error("update_display_name failed: %s", e)
        return False
