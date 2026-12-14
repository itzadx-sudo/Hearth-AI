import os
import tempfile
import unittest

from data import logger as db
from server import alert_engine
from server.api import compute_context_metrics_from_window, validate_sensor_reading
from server.device_adapter import translate_payload


class TestAlertsApiAndAdapter(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        db.refresh_paths(self._tmp.name)
        alert_engine.reset_state()

    def tearDown(self):
        db.reset_live_connections()
        db.reset_results_state()
        self._tmp.cleanup()

    def test_multi_reading_debounce_gap_and_duplicate_tick(self):
        crit = {"status": "Critical", "confidence": 0.92, "input_used": {"heart_rate": 145}}
        ok = {"status": "Healthy", "confidence": 0.95, "input_used": {"heart_rate": 72}}

        # 2 criticals < threshold(3)
        self.assertIsNone(alert_engine.check_readings_and_alert(1, [crit, crit], session_id="s1", tick=1))
        # 3rd critical on next tick triggers alert
        fired = alert_engine.check_readings_and_alert(1, [crit], session_id="s1", tick=2)
        self.assertIsNotNone(fired)
        self.assertEqual(fired["patient_id"], 1)
        # Duplicate tick ignored
        self.assertIsNone(alert_engine.check_readings_and_alert(1, [crit, crit, crit], session_id="s1", tick=2))
        # Streak carries across adjacent ticks, but resets on tick gap (3 -> 5)
        self.assertIsNone(alert_engine.check_readings_and_alert(1, [crit, crit], session_id="s1", tick=3))
        self.assertIsNone(alert_engine.check_readings_and_alert(1, [crit, ok], session_id="s1", tick=5))

    def test_validate_sensor_reading_and_device_adapter(self):
        cleaned = validate_sensor_reading({
            "patient_id": 5, "timestamp": "2026-01-01 00:00:00",
            "heart_rate": 15, "systolic_bp": 95, "diastolic_bp": 25,
            "body_temp": 36.2, "spo2": 88, "activity": "active",
        })
        self.assertEqual(cleaned["heart_rate"], 15.0)
        self.assertEqual(cleaned["activity"], 3)

        with self.assertRaises(ValueError):
            validate_sensor_reading({
                "patient_id": 5, "timestamp": "2026-01-01",
                "systolic_bp": 90, "diastolic_bp": 100,
            })

        # Single dict payload supported
        translated = translate_payload({
            "patient_id": 7, "timestamp": "2026-01-01 00:00:00",
            "vendor_bpm": 88, "vendor_oxygen": 96,
        })
        self.assertEqual(len(translated), 1)
        self.assertEqual(translated[0]["heart_rate"], 88)
        self.assertEqual(translated[0]["spo2"], 96)

    def test_context_metrics_danger_thresholds(self):
        rows = [
            {
                "avg_heart_rate": 75, "avg_systolic": 120, "avg_diastolic": 75,
                "avg_temp": 36.8, "avg_spo2": 97, "dominant_activity": 3,
                "activity_ratio": 0.9 - 0.15 * i, "avg_confidence": 0.95 - 0.12 * i,
                "critical_count": 0, "total_readings": 48,
            }
            for i in range(7)
        ]
        ctx = compute_context_metrics_from_window(rows)
        self.assertIsNotNone(ctx)
        self.assertEqual(ctx["activity_decline"]["severity"], "danger")
        self.assertEqual(ctx["confidence_trend"]["severity"], "danger")


if __name__ == "__main__":
    unittest.main()
