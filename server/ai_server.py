import asyncio
from collections import Counter, OrderedDict, defaultdict, deque
from datetime import datetime
import json
import logging
import math
import os
import re
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (
    CRITICAL_CONF_THRESHOLD,
    EXERTION_BIAS_HR,
    EXERTION_BIAS_SBP,
    LOW_CONFIDENCE_THRESHOLD,
    MAX_MSG_BYTES,
    PREDICT_EVERY_N,
    RISK_LABEL_THRESHOLD,
    SERVER_HOST as HOST,
    SERVER_PORT as PORT,
    WINDOW_DAYS,
)
from constants import FEATURE_NAMES, IDX_TO_LABEL, LABEL_TO_IDX, coerce_activity
from model.engine import DEVICE, TabNetEngine, _DEVICE_LABEL, get_engine
from model.predictor import PredictionEngine
from server import alert_engine
from server.api import validate_sensor_reading

logger = logging.getLogger(__name__)

LIVE_MODE = os.environ.get("HEARTH_LIVE_MODE", "0") == "1"
if LIVE_MODE:
    from data import logger as live_db

_MAX_CONNECTIONS = 64
_READ_TIMEOUT_SECONDS = 30.0
_MAX_WINDOW_PATIENTS = 10_000


class Colors:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"

    @classmethod
    def feature(cls, importance: float) -> str:
        if importance > 0.25:
            return cls.RED
        if importance > 0.15:
            return cls.YELLOW
        return cls.CYAN


class AsyncHearthServer:
    def __init__(self):
        self.engine: TabNetEngine = get_engine()
        self.predictor: PredictionEngine = PredictionEngine()
        if self.engine.is_ready:
            print(f"{Colors.GREEN}[OK]{Colors.RESET} Model loaded")
        else:
            print(f"{Colors.YELLOW}[INFO]{Colors.RESET} Model not trained — using NEWS2 fallback")
            print("       Train via: python -m model.engine")

        print(f"{Colors.CYAN}[INFO]{Colors.RESET} Compute device: {_DEVICE_LABEL.get(DEVICE.type, DEVICE.type)}")
        print(f"{Colors.CYAN}[INFO]{Colors.RESET} Tanaka normalization: ΔHR={EXERTION_BIAS_HR}, ΔSBP={EXERTION_BIAS_SBP}")

        self._stats = {
            "total_readings": 0, "total_patients": 0,
            "critical_count": 0, "unhealthy_count": 0, "healthy_count": 0,
        }
        self._tick = 0
        self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S") if LIVE_MODE else None
        self._conn_sem = asyncio.Semaphore(_MAX_CONNECTIONS)
        self._payload_lock = asyncio.Lock()
        self._patient_windows: "OrderedDict[int, deque]" = OrderedDict()

        if LIVE_MODE:
            live_db.init_live_db()
            print(f"{Colors.CYAN}[LIVE]{Colors.RESET} Session ID : {self._session_id}")
            print(f"{Colors.CYAN}[LIVE]{Colors.RESET} Storage    : hearth_live.db")
            print(f"{Colors.CYAN}[LIVE]{Colors.RESET} Predictions: every {PREDICT_EVERY_N} ticks (needs ≥{WINDOW_DAYS} ticks history)")

    async def start(self):
        server = await asyncio.start_server(self._handle_client, HOST, PORT)
        addr = server.sockets[0].getsockname()
        print(f"\n{Colors.GREEN}[OK]{Colors.RESET} Hearth AI Server listening on {addr[0]}:{addr[1]}")
        print(f"{Colors.BOLD}{'━' * 51}{Colors.RESET}\n")
        async with server:
            await server.serve_forever()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        addr = writer.get_extra_info("peername")
        async with self._conn_sem:
            print(f"{Colors.CYAN}[CONN]{Colors.RESET} Client connected: {addr}")
            try:
                while True:
                    header = await asyncio.wait_for(
                        reader.readexactly(4), timeout=_READ_TIMEOUT_SECONDS
                    )
                    msg_len = struct.unpack(">I", header)[0]
                    if msg_len == 0 or msg_len > MAX_MSG_BYTES:
                        print(f"{Colors.RED}[ERROR]{Colors.RESET} Invalid frame size ({msg_len:,} bytes) — dropping connection")
                        break
                    raw = await asyncio.wait_for(
                        reader.readexactly(msg_len), timeout=_READ_TIMEOUT_SECONDS
                    )
                    async with self._payload_lock:
                        await asyncio.to_thread(self._process_payload_sync, raw)
            except (asyncio.IncompleteReadError, ConnectionResetError):
                pass
            except asyncio.TimeoutError:
                logger.warning("Client %s timed out after %.0fs", addr, _READ_TIMEOUT_SECONDS)
            except Exception as e:
                print(f"{Colors.RED}[ERROR]{Colors.RESET} Client handler: {e}")
                logger.exception("Client handler error for %s", addr)
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
                print(f"{Colors.CYAN}[DISC]{Colors.RESET} Client disconnected: {addr}")

    def _aggregate_patient_summaries(
        self,
        sim_date: str,
        readings: List[dict],
        patient_reading_indices: Dict[str, List[int]],
        indices: np.ndarray,
        confidences: np.ndarray,
        attention: np.ndarray,
        per_patient_low_conf: Dict[str, int],
    ) -> Tuple[List[dict], Dict[str, int], List[dict]]:
        crit_label_idx = LABEL_TO_IDX["Critical"]
        unh_label_idx = LABEL_TO_IDX["Unhealthy"]

        def _valid_floats(idxs: List[int], key: str) -> List[float]:
            vals: List[float] = []
            for i in idxs:
                val = readings[i].get(key)
                if val is not None and not math.isnan(val):
                    vals.append(val)
            return vals

        patient_summaries: List[dict] = []
        patient_results = {"Healthy": 0, "Unhealthy": 0, "Critical": 0}
        critical_patients: List[dict] = []

        for pid, idxs in patient_reading_indices.items():
            total_readings = len(idxs)
            idx_arr = np.asarray(idxs, dtype=np.int64)
            pid_labels = indices[idx_arr]
            pid_confs = confidences[idx_arr]

            crit_mask = pid_labels == crit_label_idx
            unh_mask = pid_labels == unh_label_idx
            crit_idxs = idx_arr[crit_mask].tolist()
            critical_count = int(crit_mask.sum())
            unhealthy_count = int(unh_mask.sum())
            low_confidence_count = per_patient_low_conf.get(pid, 0)

            hr_vals = _valid_floats(idxs, "heart_rate")
            sbp_vals = _valid_floats(idxs, "systolic_bp")
            dbp_vals = _valid_floats(idxs, "diastolic_bp")
            temp_vals = _valid_floats(idxs, "body_temp")
            spo2_vals = _valid_floats(idxs, "spo2")

            act_vals = [coerce_activity(readings[i].get("activity", 0)) for i in idxs]
            dominant_activity = Counter(act_vals).most_common(1)[0][0] if act_vals else 0
            active_count = sum(1 for a in act_vals if a >= 3)
            activity_ratio = round(active_count / total_readings, 4) if total_readings > 0 else 0.0

            if critical_count > 0:
                worst_status = "Critical"
            elif unhealthy_count > 0:
                worst_status = "Unhealthy"
            else:
                worst_status = "Healthy"

            if critical_count > 0:
                status = "Critical"
            elif (total_readings == 1 and unhealthy_count > 0) or (
                unhealthy_count >= 3 and (unhealthy_count / total_readings) >= 0.10
            ):
                status = "Unhealthy"
            else:
                status = "Healthy"

            avg_confidence = round(float(pid_confs.mean()), 4)
            if critical_count > 0:
                crit_confs = confidences[crit_idxs]
                best_pos = int(np.argmax(crit_confs))
                confidence = round(float(crit_confs[best_pos]), 4)
                rep_idx = crit_idxs[best_pos]
                att_mean = attention[crit_idxs].mean(axis=0)
            else:
                confidence = avg_confidence
                rep_idx = idxs[-1]
                att_mean = attention[idx_arr].mean(axis=0)

            att_dict = {feat: round(float(att_mean[j]), 4) for j, feat in enumerate(FEATURE_NAMES)}
            rep_reading = readings[rep_idx]

            summary = {
                "patient_id":           int(pid),
                "sim_date":             sim_date,
                "heart_rate":           round(sum(hr_vals)   / len(hr_vals),   2) if hr_vals   else None,
                "systolic_bp":          round(sum(sbp_vals)  / len(sbp_vals),  2) if sbp_vals  else None,
                "diastolic_bp":         round(sum(dbp_vals)  / len(dbp_vals),  2) if dbp_vals  else None,
                "body_temp":            round(sum(temp_vals) / len(temp_vals), 2) if temp_vals else None,
                "spo2":                 round(sum(spo2_vals) / len(spo2_vals), 2) if spo2_vals else None,
                "max_heart_rate":       round(max(hr_vals),   2) if hr_vals   else None,
                "max_systolic":         round(max(sbp_vals),  2) if sbp_vals  else None,
                "max_temp":             round(max(temp_vals), 2) if temp_vals else None,
                "min_spo2":             round(min(spo2_vals), 2) if spo2_vals else None,
                "activity":             dominant_activity,
                "activity_ratio":       activity_ratio,
                "critical_count":       critical_count,
                "unhealthy_count":      unhealthy_count,
                "total_readings":       total_readings,
                "low_confidence_count": low_confidence_count,
                "worst_status":         worst_status,
                "status":               status,
                "confidence":           confidence,
                "avg_confidence":       avg_confidence,
                "attention":            att_dict,
                "input_used":           rep_reading,
            }
            patient_summaries.append(summary)
            patient_results[status] += 1

            if status == "Critical" and confidence >= CRITICAL_CONF_THRESHOLD:
                critical_patients.append({
                    "pid":            pid,
                    "conf":           confidence,
                    "critical_count": critical_count,
                    "total_readings": total_readings,
                    "attention":      att_dict,
                    "vitals":         rep_reading,
                })

        return patient_summaries, patient_results, critical_patients

    def _print_day_report(
        self,
        sim_date: str,
        n_patients: int,
        n_readings: int,
        inference_time_ms: float,
        patient_results: Dict[str, int],
        critical_patients: List[dict],
        low_conf_downgraded: int,
        high_attention_features: Dict[str, float],
    ):
        print(f"\n{Colors.BOLD}[DAY] {sim_date}{Colors.RESET} | "
              f"{n_patients} patients | {n_readings} readings | {inference_time_ms:.1f}ms")
        print(f"  {Colors.GREEN}* Healthy:{Colors.RESET}   {patient_results['Healthy']:>3} / {n_patients} patients")
        print(f"  {Colors.YELLOW}* Unhealthy:{Colors.RESET} {patient_results['Unhealthy']:>3} / {n_patients} patients")
        print(f"  {Colors.RED}* Critical:{Colors.RESET}  {patient_results['Critical']:>3} / {n_patients} patients")

        if critical_patients:
            print(f"\n  {Colors.RED}{Colors.BOLD}⚠ CRITICAL PATIENTS (conf ≥ {CRITICAL_CONF_THRESHOLD}):{Colors.RESET}")
            for cp in critical_patients[:5]:
                vitals = cp["vitals"]
                att = cp["attention"]
                parts = []
                hr = vitals.get("heart_rate")
                sbp = vitals.get("systolic_bp")
                dbp = vitals.get("diastolic_bp")
                spo = vitals.get("spo2")
                tmp = vitals.get("body_temp")
                if hr is not None and not math.isnan(hr):
                    parts.append(f"HR:{hr:.0f}")
                if sbp is not None and not math.isnan(sbp):
                    dbp_str = f"{dbp:.0f}" if dbp is not None and not math.isnan(dbp) else "?"
                    parts.append(f"BP:{sbp:.0f}/{dbp_str}")
                if spo is not None and not math.isnan(spo):
                    parts.append(f"SpO2:{spo:.0f}")
                if tmp is not None and not math.isnan(tmp):
                    parts.append(f"T:{tmp:.1f}°C")
                print(f"    {Colors.RED}-{Colors.RESET} Patient {cp['pid']} "
                      f"(Conf: {cp['conf']:.2f}, Crit: {cp['critical_count']}/{cp['total_readings']}) | "
                      f"{' | '.join(parts) if parts else 'Vitals: N/A'}")
                if att:
                    top = sorted(att.items(), key=lambda x: -x[1])[:3]
                    print(f"      {Colors.CYAN}Attention:{Colors.RESET} {', '.join(f'{f}:{v:.2f}' for f, v in top)}")
            if len(critical_patients) > 5:
                print(f"    {Colors.YELLOW}... and {len(critical_patients) - 5} more{Colors.RESET}")
        if low_conf_downgraded > 0:
            print(f"    {Colors.YELLOW}[LOW-CONF] {low_conf_downgraded} Critical reading(s) "
                  f"downgraded → Unhealthy (conf < {LOW_CONFIDENCE_THRESHOLD}){Colors.RESET}")

        if high_attention_features and n_readings > 10:
            print(f"\n  {Colors.CYAN}Feature Importance (Day Aggregate):{Colors.RESET}")
            total_att = sum(high_attention_features.values())
            if total_att > 0:
                norm_att = {k: v / total_att for k, v in high_attention_features.items()}
                top_feats = sorted(norm_att.items(), key=lambda x: -x[1])[:4]
                for feat, importance in top_feats:
                    bar = "█" * int(importance * 20) + "░" * (20 - int(importance * 20))
                    color = Colors.feature(importance)
                    print(f"    {color}{feat:<12}{Colors.RESET} {bar} {importance:.3f}")
        print()

    def _process_payload_sync(self, raw: bytes):
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            print(f"{Colors.RED}[ERROR]{Colors.RESET} Malformed JSON payload — skipping")
            return
        if not isinstance(payload, dict):
            return

        raw_sim_date = payload.get("sim_date", "Unknown")
        sim_date = (
            raw_sim_date
            if isinstance(raw_sim_date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_sim_date)
            else "Unknown"
        )
        raw_readings = payload.get("readings", [])
        if not isinstance(raw_readings, list) or not raw_readings:
            return

        readings: List[dict] = []
        for r in raw_readings:
            try:
                readings.append(validate_sensor_reading(r))
            except ValueError:
                continue
        if not readings:
            return

        start_time = time.perf_counter()

        patient_reading_indices: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(readings):
            patient_reading_indices[str(r["patient_id"])].append(i)

        indices, confidences, attention = self.engine.classify_patient_readings(
            patient_reading_indices, readings
        )

        # Vectorized < LOW_CONFIDENCE_THRESHOLD downgrade (Critical → Unhealthy)
        crit_label_idx = LABEL_TO_IDX["Critical"]
        unh_label_idx = LABEL_TO_IDX["Unhealthy"]
        low_mask = (indices == crit_label_idx) & (confidences < LOW_CONFIDENCE_THRESHOLD)
        low_conf_downgraded = int(low_mask.sum())
        per_patient_low_conf: Dict[str, int] = defaultdict(int)
        if low_conf_downgraded > 0:
            indices[low_mask] = unh_label_idx
            for i in np.flatnonzero(low_mask):
                per_patient_low_conf[str(readings[int(i)]["patient_id"])] += 1
            for pid, cnt in per_patient_low_conf.items():
                print(f"    {Colors.YELLOW}[LOW-CONF]{Colors.RESET} Patient {pid}: "
                      f"{cnt} Critical→Unhealthy reading(s) (conf < {LOW_CONFIDENCE_THRESHOLD})")

        patient_summaries, patient_results, critical_patients = self._aggregate_patient_summaries(
            sim_date, readings, patient_reading_indices,
            indices, confidences, attention, per_patient_low_conf,
        )

        col_sums = attention.sum(axis=0)
        high_attention_features = {
            feat: float(col_sums[j]) for j, feat in enumerate(FEATURE_NAMES)
        }
        inference_time = (time.perf_counter() - start_time) * 1000.0

        n_patients = len(patient_summaries)
        self._stats["total_readings"]  += len(readings)
        self._stats["total_patients"]  += n_patients
        self._stats["critical_count"]  += patient_results["Critical"]
        self._stats["unhealthy_count"] += patient_results["Unhealthy"]
        self._stats["healthy_count"]   += patient_results["Healthy"]

        self._print_day_report(
            sim_date, n_patients, len(readings), inference_time,
            patient_results, critical_patients, low_conf_downgraded,
            high_attention_features,
        )

        if LIVE_MODE:
            self._tick += 1
            tick_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._handle_live_mode_sync(
                tick_time, readings, patient_reading_indices,
                patient_summaries, indices, confidences,
            )

    def _update_patient_window(self, pid: int, summary: dict):
        if pid in self._patient_windows:
            self._patient_windows.move_to_end(pid)
            win = self._patient_windows[pid]
        else:
            if len(self._patient_windows) >= _MAX_WINDOW_PATIENTS:
                self._patient_windows.popitem(last=False)
            win = deque(maxlen=WINDOW_DAYS)
            self._patient_windows[pid] = win
        win.append(live_db.normalize_summary_row(summary))

    def _handle_live_mode_sync(
        self,
        tick_time: str,
        readings: List[dict],
        patient_reading_indices: Dict[str, List[int]],
        tick_results: List[dict],
        indices: np.ndarray,
        confidences: np.ndarray,
    ):
        live_db.store_tick_results(
            self._session_id, self._tick, tick_time, tick_results
        )

        # Update in-memory rolling windows and prepare per-patient alert inputs
        summary_by_pid = {int(s["patient_id"]): s for s in tick_results}
        alert_batch = []
        for pid_str, idxs in patient_reading_indices.items():
            pid = int(pid_str)
            summary = summary_by_pid.get(pid)
            if summary is not None:
                self._update_patient_window(pid, summary)
            # Fast path: patients with zero Critical readings only need streak reset
            if summary is not None and summary.get("critical_count", 0) == 0:
                alert_batch.append((pid, ()))
            else:
                per_reading_results = [
                    {
                        "status":     IDX_TO_LABEL[int(indices[i])],
                        "confidence": float(confidences[i]),
                        "input_used": readings[i],
                    }
                    for i in idxs
                ]
                alert_batch.append((pid, per_reading_results))

        alert_engine.evaluate_readings_batch(
            alert_batch,
            session_id=self._session_id,
            tick=self._tick,
            tick_time=tick_time,
        )

        if self._tick >= WINDOW_DAYS and self._tick % PREDICT_EVERY_N == 0:
            patient_ids = [int(s["patient_id"]) for s in tick_results]
            self._compute_live_predictions_sync(tick_time, patient_ids)

    def _compute_live_predictions_sync(self, tick_time: str, patient_ids: List[int]):
        windows_to_score: List[Tuple[int, List[dict]]] = []
        for pid in patient_ids:
            win = self._patient_windows.get(pid)
            if win is not None and len(win) >= WINDOW_DAYS:
                windows_to_score.append((pid, list(win)))

        if not windows_to_score:
            return

        batch_preds = self.predictor.run_predictions_batch(windows_to_score)
        if not batch_preds:
            return

        high_risk = []
        to_store: List[Tuple[int, dict]] = []
        model_name: Optional[str] = None

        for pid, result in batch_preds.items():
            if model_name is None and result.get("model"):
                model_name = result.get("model")

            risk_score = result.get("risk_score", 0.0)
            conf = max(risk_score, 1.0 - risk_score)
            if result.get("risk_label") == "HIGH RISK" and conf < LOW_CONFIDENCE_THRESHOLD:
                result["risk_label"] = "LOW RISK"
                result["risk_score"] = round(min(risk_score, LOW_CONFIDENCE_THRESHOLD - 0.01), 4)
                print(f"    {Colors.YELLOW}[LOW-CONF]{Colors.RESET} Patient {pid}: "
                      f"HIGH RISK→LOW RISK (conf={conf:.2f} < {LOW_CONFIDENCE_THRESHOLD})")

            to_store.append((pid, result))
            if result.get("risk_label") == "HIGH RISK":
                high_risk.append((pid, result))

        live_db.store_live_predictions(
            self._session_id, self._tick, tick_time, to_store
        )
        alert_engine.record_predictive_alerts_batch(
            to_store,
            session_id=self._session_id,
            tick=self._tick,
            tick_time=tick_time,
        )
        self._print_prediction_summary(len(to_store), high_risk, model_name=model_name)

    def _print_prediction_summary(
        self, n_assessed: int, high_risk: list, model_name: Optional[str] = None
    ):
        if n_assessed == 0:
            return
        model_tag = f" | {model_name}" if model_name else ""
        print(f"  {Colors.MAGENTA}{Colors.BOLD}> 7-DAY RISK PREDICTIONS  "
              f"(tick {self._tick}{model_tag}){Colors.RESET}")
        print(f"    {Colors.CYAN}Assessed : {n_assessed} patients{Colors.RESET}")
        if high_risk:
            print(f"    {Colors.RED}HIGH RISK: {len(high_risk)} patient(s){Colors.RESET}")
            for pid, result in high_risk[:5]:
                score = result.get("risk_score", 0)
                factors = result.get("top_factors", [])
                fstr = ", ".join(factors[:3]) if factors else "—"
                print(f"      {Colors.RED}-{Colors.RESET} Patient {pid:<6} "
                      f"score={score:.3f}  [{fstr}]")
            if len(high_risk) > 5:
                print(f"      {Colors.YELLOW}... and {len(high_risk)-5} more{Colors.RESET}")
        else:
            print(f"    {Colors.GREEN}No HIGH RISK patients at this horizon{Colors.RESET}")
        print()

    def print_session_summary(self):
        print(f"\n{Colors.BOLD}{'━' * 51}{Colors.RESET}")
        print(f"{Colors.BOLD}SESSION SUMMARY{Colors.RESET}")
        print(f"  Total Readings:  {self._stats['total_readings']:,}")
        print(f"  Total Patients:  {self._stats['total_patients']:,}")
        print(f"  {Colors.GREEN}Healthy:{Colors.RESET}        {self._stats['healthy_count']:,}")
        print(f"  {Colors.YELLOW}Unhealthy:{Colors.RESET}      {self._stats['unhealthy_count']:,}")
        print(f"  {Colors.RED}Critical:{Colors.RESET}       {self._stats['critical_count']:,}")
        if LIVE_MODE and self._session_id:
            try:
                summary = live_db.get_session_summary(self._session_id)
                preds = live_db.get_latest_predictions(self._session_id)
                hr_cnt = sum(
                    1 for p in preds
                    if p.get("risk_label") == "HIGH RISK"
                    or (p.get("risk_score") or 0) >= RISK_LABEL_THRESHOLD
                )
                print(f"  {Colors.CYAN}Live Session:{Colors.RESET}   {self._session_id}")
                print(f"  {Colors.CYAN}Total Ticks:{Colors.RESET}    {summary.get('total_ticks', 0)}")
                print(f"  {Colors.MAGENTA}High Risk:{Colors.RESET}      {hr_cnt} / {len(preds)} predicted")
            except Exception:
                pass
        print(f"{Colors.BOLD}{'━' * 51}{Colors.RESET}\n")


async def main():
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    server = AsyncHearthServer()
    try:
        await server.start()
    except KeyboardInterrupt:
        server.print_session_summary()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped.")
