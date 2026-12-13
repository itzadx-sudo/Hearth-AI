
import asyncio
import json
import os
import random
import struct
import sys
from datetime import datetime, timedelta
from typing import List, Optional

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (SERVER_HOST as HOST, SERVER_PORT as PORT,
                    DEFAULT_READINGS_PER_HOUR, MAX_READINGS_PER_HOUR)
LIVE_MODE         = os.environ.get("HEARTH_LIVE_MODE", "0") == "1"
N_PATIENTS        = int(os.environ.get("LIVE_N_PATIENTS", "50"))
TICK_SECONDS      = float(os.environ.get("LIVE_TICK_SECONDS", "2.0"))
READINGS_PER_HOUR = max(
    1,
    min(
        MAX_READINGS_PER_HOUR,
        int(os.environ.get("LIVE_READINGS_PER_HOUR", str(DEFAULT_READINGS_PER_HOUR))),
    ),
)
SECONDS_PER_DAY = 1.0  # replay speed: 1 real second = 1 sim day



class AsyncTCPClient:

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self._connected = False

    async def connect(self, retries: int = 5, delay: float = 2.0) -> bool:
        for attempt in range(retries):
            try:
                self.reader, self.writer = await asyncio.open_connection(
                    self.host, self.port
                )
                self._connected = True
                mode = "LIVE" if LIVE_MODE else "SIMULATOR"
                print(f"[{mode}] Connected to AI Server at {self.host}:{self.port}")
                return True
            except (ConnectionRefusedError, OSError) as e:
                if attempt < retries - 1:
                    print(f"[CONN] Connection refused (attempt {attempt+1}/{retries}). "
                          f"Retrying in {delay}s...")
                    await asyncio.sleep(delay)
                else:
                    print(f"[CONN] AI Server unreachable after {retries} attempts: {e}")
                    return False
        return False

    async def send_framed(self, data: bytes) -> bool:
        # 4-byte big-endian length prefix + payload
        if not self._connected or self.writer is None:
            return False
        try:
            frame = struct.pack(">I", len(data)) + data
            self.writer.write(frame)
            await self.writer.drain()
            return True
        except (ConnectionResetError, BrokenPipeError, OSError) as e:
            print(f"[CONN] Send failed: {e}")
            self._connected = False
            return False

    async def reconnect(self) -> bool:
        await self.close()
        print("[CONN] Attempting reconnection...")
        return await self.connect(retries=3, delay=1.0)

    async def close(self):
        if self.writer:
            try:
                self.writer.close()
                await self.writer.wait_closed()
            except Exception:
                pass
        self._connected = False
        self.reader = None
        self.writer = None



# v != v is the classic NaN check
def _nan_to_none(v):
    if isinstance(v, float) and v != v:
        return None
    return v


class Patient:

    def __init__(self, patient_id: int):
        from data.generator import PatientTrajectory
        self.patient_id = patient_id
        self._traj = PatientTrajectory(patient_id=patient_id)
        self.profile = self._traj.profile
        self.base = self._traj.base

    def next_day_readings(self, sim_dt: datetime, readings_per_hour: int) -> List[dict]:
        """Generate all N = readings_per_hour * 24 readings for one simulated day."""
        day_readings = self._traj.generate_day(sim_dt, readings_per_hour)
        for r in day_readings:
            r.pop("_status", None)
        return day_readings

    def next_reading(self) -> dict:
        """Single-reading helper (kept for compatibility)."""
        now = datetime.now()
        self._traj.begin_day(1)
        raw = self._traj.sample_slot(now.hour, 0)
        from data.generator import inject_sensor_dropout
        dropped = inject_sensor_dropout(raw, self._traj.noise_rng)
        return {
            "patient_id":   self.patient_id,
            "timestamp":    now.strftime("%Y-%m-%d %H:%M:%S"),
            "heart_rate":   _nan_to_none(dropped["hr"]),
            "systolic_bp":  dropped["sbp"],
            "diastolic_bp": dropped["dbp"],
            "body_temp":    _nan_to_none(dropped["temp"]),
            "spo2":         _nan_to_none(dropped["spo2"]),
            "activity":     dropped["activity"],
        }


async def broadcast_live(client: AsyncTCPClient, patients: List[Patient]):
    tick = 0
    sim_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    readings_per_day = READINGS_PER_HOUR * 24

    while True:
        tick += 1
        start = asyncio.get_running_loop().time()
        sim_dt = sim_start + timedelta(days=tick - 1)
        sim_date = sim_dt.strftime("%Y-%m-%d")

        readings = []
        for p in patients:
            readings.extend(p.next_day_readings(sim_dt, READINGS_PER_HOUR))

        payload = {"sim_date": sim_date, "readings": readings}
        data_bytes = json.dumps(payload).encode("utf-8")

        success = await client.send_framed(data_bytes)
        if not success:
            if await client.reconnect():
                success = await client.send_framed(data_bytes)
            if not success:
                print(f"[LIVE] Day {tick} ({sim_date}): send failed — skipping")
                await asyncio.sleep(TICK_SECONDS)
                continue

        print(f"[DAY {tick:>4}] {sim_date} | "
              f"{len(patients)} patients × {readings_per_day} rdgs/day "
              f"({len(readings):,} total) | tick={TICK_SECONDS:.1f}s")

        elapsed = asyncio.get_running_loop().time() - start
        await asyncio.sleep(max(0.0, TICK_SECONDS - elapsed))


async def run_live_mode():
    print("=" * 60)
    print("   Hearth AI — Live Real-Time Simulator")
    print("=" * 60)
    print(f"\n[LIVE] Initialising {N_PATIENTS} patients...")

    patients = [Patient(i + 1) for i in range(N_PATIENTS)]

    profile_counts = {}
    for p in patients:
        profile_counts[p.profile] = profile_counts.get(p.profile, 0) + 1
    for prof, count in sorted(profile_counts.items()):
        print(f"       {prof:<12} {count} patients")

    print(f"\n[LIVE] Reads/hr  : {READINGS_PER_HOUR} ({READINGS_PER_HOUR * 24} readings/patient/day)")
    print(f"[LIVE] Tick rate : {TICK_SECONDS:.1f}s per simulated day")
    print(f"[LIVE] Target    : {HOST}:{PORT}")
    print()

    client = AsyncTCPClient(HOST, PORT)
    if not await client.connect():
        sys.exit(1)

    print("[LIVE] Streaming started — press Ctrl+C to stop.\n")
    try:
        await broadcast_live(client, patients)
    except (asyncio.CancelledError, KeyboardInterrupt):
        print("\n[LIVE] Stopped by user.")
    except Exception as e:
        print(f"\n[LIVE] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await client.close()
        print("[LIVE] Connection closed.")



async def broadcast_replay(client: AsyncTCPClient, dates: List[str]):
    from data.logger import get_readings_for_date

    total_days = len(dates)
    for index, sim_date in enumerate(dates):
        start_time = asyncio.get_running_loop().time()

        readings = get_readings_for_date(sim_date)
        if not readings:
            print(f"[DAY {index+1}/{total_days}] {sim_date} | No readings (skipped)")
            continue

        # convert float NaNs to None so JSON stays valid
        clean_readings = []
        for r in readings:
            clean_readings.append({
                "patient_id":   r["patient_id"],
                "timestamp":    r["timestamp"],
                "heart_rate":   _nan_to_none(r.get("heart_rate")),
                "systolic_bp":  _nan_to_none(r.get("systolic_bp")),
                "diastolic_bp": _nan_to_none(r.get("diastolic_bp")),
                "body_temp":    _nan_to_none(r.get("body_temp")),
                "spo2":         _nan_to_none(r.get("spo2")),
                "activity":     r.get("activity"),
            })

        payload = {"sim_date": sim_date, "readings": clean_readings}
        data_bytes = json.dumps(payload).encode("utf-8")

        success = await client.send_framed(data_bytes)
        if not success:
            if await client.reconnect():
                success = await client.send_framed(data_bytes)
            if not success:
                print(f"[SIMULATOR] Failed to send day {sim_date} after reconnect")
                continue

        n_pts = len({r["patient_id"] for r in clean_readings})
        print(f"[DAY {index+1}/{total_days}] {sim_date} | "
              f"Sent {len(clean_readings):,} readings across {n_pts:,} patients")

        elapsed = asyncio.get_running_loop().time() - start_time
        await asyncio.sleep(max(0.0, SECONDS_PER_DAY - elapsed))


async def run_replay_mode():
    from data.logger import get_dates_available

    print("=" * 60)
    print("   Hearth AI — Async IoT Edge Simulator (Replay)")
    print("=" * 60)
    print()

    dates = get_dates_available()
    if not dates:
        print("[SIMULATOR] Error: No sensor data found in database.")
        print("            Run data_generator.py to seed the database first.")
        sys.exit(1)

    sim_start = os.environ.get("SIM_START_DATE")
    sim_end = os.environ.get("SIM_END_DATE")

    if sim_start:
        dates = [d for d in dates if d >= sim_start]
        print(f"[SIMULATOR] SIM_START_DATE={sim_start}: "
              f"replaying from {dates[0] if dates else '(none)'}")
    if sim_end:
        dates = [d for d in dates if d < sim_end]
        print(f"[SIMULATOR] SIM_END_DATE={sim_end}: "
              f"replaying up to (not including) {sim_end}")

    if not dates:
        print("[SIMULATOR] No dates remain after applying filters.")
        sys.exit(1)

    print(f"[SIMULATOR] Found {len(dates)} days of historical data")
    print(f"[SIMULATOR] Broadcast rate: 1 day per {SECONDS_PER_DAY:.1f} second(s)")
    print()

    client = AsyncTCPClient(HOST, PORT)
    if not await client.connect():
        sys.exit(1)

    print("[SIMULATOR] Beginning telemetry broadcast...\n")
    try:
        await broadcast_replay(client, dates)
        print("\n[SIMULATOR] Reached end of historical data.")
    except asyncio.CancelledError:
        print("\n[SIMULATOR] Broadcast cancelled.")
    except KeyboardInterrupt:
        print("\n[SIMULATOR] Stopped by user.")
    except Exception as e:
        print(f"\n[SIMULATOR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await client.close()
        print("[SIMULATOR] Connection closed.")



async def main():
    if LIVE_MODE:
        await run_live_mode()
    else:
        await run_replay_mode()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[SIMULATOR] Interrupted.")
