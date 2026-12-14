import os
import tempfile
import unittest

import numpy as np
import torch

from model.engine import DeviceRingBuffer, TabNetEngine
from model.layers import GhostBatchNorm, TabNet
from model.predictor import (
    RISK_FEATURE_NAMES,
    PredictionEngine,
    _fit_platt_calibration,
    engineer_features_from_window,
    vectorize_window_features,
)


class TestModelAndPredictor(unittest.TestCase):
    def test_ghost_batch_norm_trailing_size_one(self):
        gbn = GhostBatchNorm(16, virtual_batch_size=128)
        gbn.train()
        for n in (129, 257):
            out = gbn(torch.randn(n, 16))
            self.assertEqual(out.shape, (n, 16))

    def test_tabnet_risk_only_head(self):
        m = TabNet(input_dim=len(RISK_FEATURE_NAMES), output_dim=0, virtual_batch_size=128)
        m.train()
        s, r, a = m(torch.randn(129, len(RISK_FEATURE_NAMES)), return_attention=True)
        self.assertIsNone(s)
        self.assertEqual(r.shape, (129, 1))
        self.assertEqual(a.shape, (129, len(RISK_FEATURE_NAMES)))

    def test_ring_buffer_cpu_lru_and_predict_risk_isolation(self):
        buf = DeviceRingBuffer(buffer_size=4, max_patients=2)
        for pid in ("1", "2", "3"):
            buf.push_and_impute(pid, np.array([0.5, 0.5, 0.5, 0.5, 0.9, 0.0], dtype=np.float32))
        self.assertEqual(len(buf._buffers), 2)
        self.assertNotIn("1", buf._buffers)

        eng = TabNetEngine(checkpoint_path="hearth_tabnet.pth")
        self.assertTrue(eng.is_ready)
        r = {"heart_rate": 74, "systolic_bp": 120, "diastolic_bp": 78, "body_temp": 36.7, "spo2": 98, "activity": 1}
        eng.impute_all_patients({"1": [0]}, [r])
        before_buf = eng.ring_buffer._buffers["1"][0].copy()
        before_pos = eng.ring_buffer._buffers["1"][1]

        window = [
            {"avg_heart_rate": 110, "avg_systolic": 145, "avg_diastolic": 88, "avg_temp": 38.0, "avg_spo2": 93, "dominant_activity": 3}
            for _ in range(7)
        ]
        res = eng.predict_risk("1", window)
        self.assertIsNotNone(res)
        self.assertEqual(eng.ring_buffer._buffers["1"][1], before_pos)
        self.assertTrue(np.array_equal(np.nan_to_num(eng.ring_buffer._buffers["1"][0]), np.nan_to_num(before_buf)))

    def test_stage2_feature_engineering_and_mismatched_checkpoint_rejection(self):
        window = [
            {
                "avg_heart_rate": 75 + i,
                "avg_systolic": 120 + i,
                "avg_diastolic": 78,
                "avg_temp": 36.7 + 0.1 * i,
                "avg_spo2": 98 - 0.3 * i,
                "dominant_activity": 2 if i < 4 else 0,
                "activity_ratio": 0.4 if i < 4 else 0.0,
                "max_heart_rate": 95 + i,
                "max_systolic": 135 + i,
                "max_temp": 37.0 + 0.1 * i,
                "min_spo2": 95 - 0.5 * i,
                "critical_count": 0,
                "total_readings": 48,
                "avg_confidence": 0.9,
            }
            for i in range(7)
        ]
        feats = engineer_features_from_window(window)
        vec = vectorize_window_features(feats)
        self.assertEqual(vec.shape, (len(RISK_FEATURE_NAMES),))
        self.assertFalse(np.isnan(vec).any())

        # Incompatible checkpoint (Stage-1 passed as Stage-2) must fail cleanly to fallback
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = os.path.join(tmp, "bad_risk.pth")
            torch.save({"input_dim": 8, "output_dim": 3, "model_state_dict": {}}, bad_path)
            pred = PredictionEngine(checkpoint_path=bad_path)
            self.assertFalse(pred.is_risk_model_ready)

    def test_critical_escalation_rate_invariance_and_platt_calibration(self):
        self.assertNotIn("confidence_trend", RISK_FEATURE_NAMES)
        w_12 = [
            {"avg_heart_rate": 75, "avg_systolic": 120, "avg_diastolic": 78, "avg_temp": 36.7, "avg_spo2": 97,
             "critical_count": i, "total_readings": 288}
            for i in range(7)
        ]
        w_24 = [
            {**r, "critical_count": r["critical_count"] * 2, "total_readings": r["total_readings"] * 2}
            for r in w_12
        ]
        f12 = engineer_features_from_window(w_12)
        f24 = engineer_features_from_window(w_24)
        self.assertAlmostEqual(f12["critical_escalation"], f24["critical_escalation"], places=8)

        rng = np.random.default_rng(7)
        true_logits = rng.normal(-1.5, 1.5, size=2000)
        true_probs = 1.0 / (1.0 + np.exp(-true_logits))
        labels = (rng.random(2000) < true_probs).astype(np.float64)
        # Simulate pos_weight shift + overconfidence (2x stretch + 1.8 bias)
        distorted_logits = 2.0 * true_logits + 1.8
        scale, bias = _fit_platt_calibration(distorted_logits, labels, init_bias=-1.5)
        cal_probs = 1.0 / (1.0 + np.exp(-(distorted_logits * scale + bias)))
        self.assertGreater(scale, 0.0)
        self.assertAlmostEqual(float(cal_probs.mean()), float(labels.mean()), delta=0.02)


if __name__ == "__main__":
    unittest.main()
