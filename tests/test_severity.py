import unittest
import pandas as pd

from constants import classify_severity, coerce_activity, news2_score
from data.generator import _sample_status
from model.engine import derive_severity, derive_severity_vectorized


class TestSeverityParity(unittest.TestCase):
    def test_news2_has_no_float_gaps(self):
        self.assertEqual(news2_score(130.5, 120.0, 36.8, 98.0)[0], 3)
        self.assertEqual(news2_score(40.5, 120.0, 36.8, 98.0)[0], 1)
        self.assertEqual(news2_score(110.5, 120.0, 36.8, 98.0)[0], 2)
        self.assertEqual(news2_score(72.0, 120.0, 36.8, 91.5)[0], 2)
        self.assertEqual(news2_score(72.0, 90.5, 36.8, 98.0)[0], 2)
        self.assertEqual(news2_score(72.0, 120.0, 35.05, 98.0)[0], 1)
        self.assertEqual(news2_score(72.0, 120.0, 39.05, 98.0)[0], 2)

    def test_zero_vital_not_treated_as_missing(self):
        self.assertEqual(
            derive_severity({"heart_rate": 0.0, "systolic_bp": 120.0, "body_temp": 36.8, "spo2": 98.0}),
            "Critical",
        )

    def test_geriatric_escalation_and_full_parity(self):
        cases = [
            {"heart_rate": 95.0, "systolic_bp": 105.0, "body_temp": 36.8, "spo2": 98.0, "activity": 0},
            {"heart_rate": 130.5, "systolic_bp": 120.0, "body_temp": 36.8, "spo2": 98.0, "activity": 0},
            {"heart_rate": 110.0, "systolic_bp": 125.0, "body_temp": 36.8, "spo2": 98.0, "activity": 3},
            {"heart_rate": 72.0, "systolic_bp": 120.0, "body_temp": 36.8, "spo2": 98.0, "activity": 0},
            {"heart_rate": 72.0, "systolic_bp": 120.0, "body_temp": 38.5, "spo2": 94.5, "activity": 0},
            {"heart_rate": 105.0, "systolic_bp": 100.0, "body_temp": 36.8, "spo2": 98.0, "activity": "resting"},
        ]
        df = pd.DataFrame(cases)
        vec = derive_severity_vectorized(df).tolist()
        for row, v_lbl in zip(cases, vec):
            is_act = coerce_activity(row["activity"]) >= 3
            s_eng = derive_severity(row)
            s_gen = _sample_status(row["heart_rate"], row["systolic_bp"], row["spo2"], row["body_temp"], is_active=is_act)
            s_const = classify_severity(row["heart_rate"], row["systolic_bp"], row["body_temp"], row["spo2"], is_active=is_act)
            self.assertEqual(s_eng, v_lbl)
            self.assertEqual(s_gen, v_lbl)
            self.assertEqual(s_const, v_lbl)
        self.assertEqual(vec[0], "Critical")

    def test_coerce_activity(self):
        self.assertEqual(coerce_activity("active"), 3)
        self.assertEqual(coerce_activity("resting"), 0)
        self.assertEqual(coerce_activity("vigorous"), 4)
        self.assertEqual(coerce_activity(10), 5)
        self.assertEqual(coerce_activity(-2), 0)
        self.assertEqual(coerce_activity(None), 0)


if __name__ == "__main__":
    unittest.main()
