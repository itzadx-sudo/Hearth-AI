import os
import sqlite3
import tempfile
import unittest

from data.generator import generate_to_db
from data import logger as db


class TestMigrationsAndStorage(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        db.refresh_paths(self._tmp.name)

    def tearDown(self):
        db.reset_live_connections()
        db.reset_results_state()
        self._tmp.cleanup()

    def test_legacy_live_db_migration_and_indexes(self):
        live_path = os.path.join(self._tmp.name, "hearth_live.db")
        conn = sqlite3.connect(live_path)
        conn.execute(
            "CREATE TABLE live_tick_results ("
            "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, tick INTEGER NOT NULL, "
            "tick_time TEXT NOT NULL, patient_id INTEGER NOT NULL, status TEXT, "
            "confidence REAL, heart_rate REAL, systolic_bp REAL, diastolic_bp REAL, "
            "body_temp REAL, spo2 REAL, activity INTEGER, attention_weights TEXT)"
        )
        conn.execute(
            "CREATE TABLE live_predictions ("
            "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, computed_at_tick INTEGER NOT NULL, "
            "computed_at_time TEXT NOT NULL, patient_id INTEGER NOT NULL, risk_label TEXT, "
            "risk_score REAL, top_factors TEXT, window_ticks INTEGER DEFAULT 7)"
        )
        conn.commit()
        conn.close()

        db.init_live_db()
        with sqlite3.connect(live_path) as check:
            self.assertEqual(check.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
            ltr_cols = {r[1] for r in check.execute("PRAGMA table_info(live_tick_results)").fetchall()}
            lp_cols = {r[1] for r in check.execute("PRAGMA table_info(live_predictions)").fetchall()}
            self.assertTrue({"sim_date", "worst_status", "critical_count", "total_readings"}.issubset(ltr_cols))
            self.assertIn("model", lp_cols)
            idxs = {r[1] for r in check.execute("SELECT * FROM sqlite_master WHERE type='index'").fetchall()}
            self.assertTrue({"idx_ltr_sess_tick", "idx_lp_sess_pid_tick", "idx_live_alert_sess_id"}.issubset(idxs))

    def test_live_history_limit_and_threshold_consistency(self):
        for t in range(1, 25):
            db.store_tick_results("s1", t, "2026-01-01 00:00:00", [{"patient_id": 1, "status": "Healthy", "heart_rate": 72}])
        p = db.search_live_patient("s1", 1, limit=10)
        self.assertEqual(len(p["history"]), 10)
        self.assertEqual(p["history"][0]["tick"], 15)
        self.assertEqual(p["history"][-1]["tick"], 24)

        db.store_live_predictions("s1", 10, "2026-01-01 00:00:00", [
            (1, {"risk_label": "LOW RISK", "risk_score": 0.52, "top_factors": ["spo2"], "model": "S2"}),
            (2, {"risk_label": "HIGH RISK", "risk_score": 0.62, "top_factors": ["spo2"], "model": "S2"}),
        ])
        summary = db.get_session_summary("s1")
        self.assertEqual(summary["high_risk_patients"], 1)

    def test_generator_seed_and_overwrite(self):
        db1 = os.path.join(self._tmp.name, "g1.db")
        db2 = os.path.join(self._tmp.name, "g2.db")
        generate_to_db(2, 2, readings_per_hour=2, seed=42, sensor_db_path=db1)
        generate_to_db(2, 2, readings_per_hour=2, seed=42, sensor_db_path=db1)
        generate_to_db(2, 2, readings_per_hour=2, seed=123, sensor_db_path=db2)
        r1 = sqlite3.connect(db1).execute("SELECT heart_rate, systolic_bp FROM sensor_data").fetchall()
        r2 = sqlite3.connect(db2).execute("SELECT heart_rate, systolic_bp FROM sensor_data").fetchall()
        self.assertEqual(len(r1), 192)
        self.assertNotEqual(r1, r2)


if __name__ == "__main__":
    unittest.main()
