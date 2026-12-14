import hashlib
import os
import sqlite3
import tempfile
import unittest

from auth import db as auth_db
from data import logger as live_db
from ui import gui


class TestAuthAndApiSecurity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        live_db.refresh_paths(self._tmp.name)
        auth_db.refresh_db_path(os.path.join(self._tmp.name, "user.db"))
        gui._app_initted = False
        gui.reset_rate_limits()
        gui.init_app(start_background=False)
        self.client = gui.app.test_client()

    def tearDown(self):
        live_db.reset_live_connections()
        live_db.reset_results_state()
        self._tmp.cleanup()

    def test_salted_password_and_legacy_sha256_upgrade(self):
        self.assertTrue(auth_db.create_user("alice", "s3cr3tPass", "guardian"))
        with sqlite3.connect(auth_db.DB_PATH) as conn:
            stored = conn.execute("SELECT password_hash FROM users WHERE username='alice'").fetchone()[0]
            self.assertIn(":", stored)
            legacy_hash = hashlib.sha256(b"oldpass").hexdigest()
            conn.execute(
                "INSERT INTO users (username, password_hash, role) VALUES ('legacy', ?, 'guardian')",
                (legacy_hash,),
            )
            conn.commit()
        self.assertIsNotNone(auth_db.verify_user("legacy", "oldpass"))
        with sqlite3.connect(auth_db.DB_PATH) as conn:
            upgraded = conn.execute("SELECT password_hash FROM users WHERE username='legacy'").fetchone()[0]
            self.assertIn(":", upgraded)

    def test_signup_rejects_xss_usernames_and_non_dict_json(self):
        r = self.client.post("/api/signup", json={"username": "<img src=x onerror=alert(1)>", "password": "pw"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/login", json=["not", "a", "dict"])
        self.assertEqual(r.status_code, 400)

    def test_csrf_origin_headers_and_logout_method(self):
        r = self.client.post(
            "/api/login",
            json={"username": "admin", "password": "adminpassword"},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(r.status_code, 403)
        r = self.client.post("/api/login", json={"username": "admin", "password": "adminpassword"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(self.client.get("/api/logout").status_code, 405)
        self.assertEqual(self.client.post("/api/retrain").status_code, 410)

    def test_guardian_patient_scoping(self):
        live_db.store_tick_results("s_rbac", 1, "2026-01-01 00:00:00", [
            {"patient_id": 1, "status": "Healthy", "heart_rate": 72},
            {"patient_id": 2, "status": "Critical", "heart_rate": 145},
        ])
        self.assertTrue(auth_db.create_user("guard1", "pw123", "guardian"))
        self.assertTrue(auth_db.assign_patient("guard1", 1))

        r = self.client.post("/api/login", json={"username": "guard1", "password": "pw123"})
        self.assertEqual(r.status_code, 200)
        ov = self.client.get("/api/overview").get_json()
        self.assertEqual([p["patient_id"] for p in ov["patients"]], [1])
        self.assertEqual(self.client.get("/api/patient/2").status_code, 403)
        self.assertEqual(self.client.get("/api/patients/2").status_code, 403)
        self.assertEqual(self.client.get("/api/patient/1").status_code, 200)
        self.assertEqual(self.client.post("/api/retrain").status_code, 403)


if __name__ == "__main__":
    unittest.main()
