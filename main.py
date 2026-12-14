import multiprocessing
import os
import runpy
import signal
import socket
import subprocess
import sys
import threading
import time

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from paths import BASE_DIR, _path

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import (
    DASHBOARD_PORT,
    DEFAULT_READINGS_PER_HOUR,
    MAX_READINGS_PER_HOUR,
    SERVER_HOST,
    SERVER_PORT,
)

SYSTEM_NAME = "HearthAI"


def _banner(subtitle=None):
    os.system('cls' if os.name == 'nt' else 'clear')
    print(f"   {SYSTEM_NAME}")
    print(f"   {subtitle or 'Web Dashboard Launcher'}")


# pipe subprocess stdout to our terminal in real time
def _drain_output(proc):
    try:
        for line in iter(proc.stdout.readline, b''):
            sys.stdout.write(line.decode('utf-8', errors='replace'))
            sys.stdout.flush()
    except Exception:
        pass


def _launch(label, script, *, pipe=True, fatal=False, extra_env=None):
    print(label)
    try:
        env = {**os.environ}
        env['PYTHONUTF8'] = '1'
        env['PYTHONIOENCODING'] = 'utf-8'
        if pipe:
            env['PYTHONUNBUFFERED'] = '1'
        if extra_env:
            env.update(extra_env)
        args = [sys.executable] + (['-u'] if pipe else []) + [_path(script)]
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE if pipe else subprocess.DEVNULL,
            stderr=subprocess.STDOUT if pipe else subprocess.DEVNULL,
            env=env,
        )
        if pipe:
            threading.Thread(
                target=_drain_output, args=(proc,), daemon=True
            ).start()
        print(f"      [OK] PID {proc.pid}")
        return proc
    except Exception as e:
        print(f"      [ERROR] {e}")
        if fatal:
            sys.exit(1)
        return None


def _free_port(port: int):
    """Terminate stale processes LISTENING on `port` (never client sockets or self)."""
    my_pid = os.getpid()
    killed = False
    try:
        if os.name == 'nt':
            result = subprocess.run(
                ["netstat", "-ano", "-p", "TCP"],
                capture_output=True, text=True, check=False,
            )
            pids = set()
            for line in result.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 5 and parts[3].upper() == "LISTENING" and parts[1].endswith(f":{port}"):
                    try:
                        pid = int(parts[4])
                        if pid != my_pid and pid > 0:
                            pids.add(pid)
                    except ValueError:
                        pass
            for pid in pids:
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
                killed = True
        else:
            result = subprocess.run(
                ["lsof", "-ti", f"TCP:{port}", "-sTCP:LISTEN"],
                capture_output=True, text=True, check=False,
            )
            for raw_pid in result.stdout.strip().split():
                try:
                    pid = int(raw_pid)
                    if pid != my_pid and pid > 0:
                        os.kill(pid, signal.SIGTERM)
                        killed = True
                except (ValueError, ProcessLookupError, PermissionError):
                    pass
        if killed:
            time.sleep(0.5)
    except Exception:
        pass


def _wait_for_server(host, port, timeout=60, proc=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            print(f"      [ERROR] AI Server exited early (code {proc.returncode}).")
            return False
        try:
            with socket.create_connection((host, port), timeout=1):
                print(f"      [OK] Server accepting connections on {host}:{port}")
                return True
        except (ConnectionRefusedError, OSError):
            time.sleep(0.5)
    return False


def main():
    _banner()
    print("  " + "=" * 44)
    print()

    try:
        from ui.gui import run_gui_in_thread
    except ImportError as e:
        print(f"[ERROR] Could not import ui.gui: {e}")
        print("       Ensure Flask is installed: pip install flask")
        input("Press Enter to exit...")
        sys.exit(1)

    from model.engine import CHECKPOINT_PATH as _CKPT_PATH

    # no checkpoint found — offer inline training before proceeding
    if not os.path.exists(_CKPT_PATH):
        print("[INFO] No trained model found.")
        print()
        print("  [T] Train model now")
        print("  [Q] Quit")
        print()
        try:
            choice = input("Choice: ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            return

        if choice != 'T':
            return

        try:
            p_raw = input("\nNumber of patients  (default 200): ").strip()
            tr_patients = int(p_raw) if p_raw else 200
            tr_patients = max(1, min(tr_patients, 10000))

            d_raw = input("Number of days      (default 60):  ").strip()
            tr_days = int(d_raw) if d_raw else 60
            tr_days = max(1, min(tr_days, 730))

            r_raw = input(f"Sensor reads/hour   (default {DEFAULT_READINGS_PER_HOUR}):  ").strip()
            tr_rph = int(r_raw) if r_raw else DEFAULT_READINGS_PER_HOUR
            tr_rph = max(1, min(tr_rph, MAX_READINGS_PER_HOUR))
        except (ValueError, EOFError, KeyboardInterrupt):
            print("[ERROR] Invalid input.")
            return

        print()
        print(f"[1/3] Generating training data ({tr_patients} patients, {tr_days} days, {tr_rph} reads/hr)...")
        try:
            from data.generator import generate_to_db
            generate_to_db(
                num_patients=tr_patients,
                num_days=tr_days,
                readings_per_hour=tr_rph,
            )
        except Exception as e:
            print(f"[ERROR] Data generation failed: {e}")
            return

        print("[2/3] Training Stage-1 TabNet status model...")
        try:
            from model.engine import get_engine
            get_engine().train_from_db()
        except Exception as e:
            print(f"[ERROR] Stage-1 training failed: {e}")
            return

        print("[3/3] Training Stage-2 7-Day Risk TabNet model...")
        try:
            from model.predictor import get_predictor
            get_predictor().train_from_db()
        except Exception as e:
            print(f"[WARN] Stage-2 risk training failed ({e}) — will use Stage-1 fallback.")

        print("[OK] Model training complete.\n")

    try:
        n_raw = input("\nLive patients  [1-500]  (default 50): ").strip()
        n_patients = int(n_raw) if n_raw else 50
        n_patients = max(1, min(n_patients, 500))

        r_raw = input(f"Reads/hour     [1-{MAX_READINGS_PER_HOUR}]   (default {DEFAULT_READINGS_PER_HOUR}): ").strip()
        reads_per_hr = int(r_raw) if r_raw else DEFAULT_READINGS_PER_HOUR
        reads_per_hr = max(1, min(reads_per_hr, MAX_READINGS_PER_HOUR))

        t_raw = input("Sec per day    [0.5-30] (default 2.0): ").strip()
        tick = float(t_raw) if t_raw else 2.0
        tick = max(0.5, min(tick, 30.0))

        p_raw = input(f"Dashboard port          (default {DASHBOARD_PORT}): ").strip()
        port = int(p_raw) if p_raw else DASHBOARD_PORT
    except (ValueError, EOFError, KeyboardInterrupt):
        print("[ERROR] Invalid input.")
        return

    live_env = {
        'LIVE_N_PATIENTS':        str(n_patients),
        'LIVE_READINGS_PER_HOUR': str(reads_per_hr),
        'LIVE_TICK_SECONDS':      f"{tick:.1f}",
        'HEARTH_LIVE_MODE':       '1',
    }

    _free_port(SERVER_PORT)
    server = _launch("[1/3] Launching AI Server...", os.path.join("server", "ai_server.py"),
                     fatal=True, extra_env=live_env)
    if server is None or not _wait_for_server(SERVER_HOST, SERVER_PORT, proc=server):
        print("[ERROR] AI Server did not become ready. Aborting.")
        if server is not None and server.poll() is None:
            server.terminate()
        return

    sim = _launch("[2/3] Starting Live Simulator...",
                  os.path.join("iot", "simulator.py"), extra_env=live_env)

    print("[3/3] Starting Web Dashboard...")
    _free_port(port)
    run_gui_in_thread(port=port, open_browser=True)

    print(f" HEARTH AI LIVE + DASHBOARD — {n_patients} patients × {reads_per_hr}/hr ({reads_per_hr * 24}/day) @ {tick:.1f}s/day")
    print(f" Dashboard: http://localhost:{port}  |  Press Ctrl+C to stop.\n")

    try:
        while True:
            time.sleep(1)
            if server is not None and server.poll() is not None:
                print("\n[ERROR] AI Server stopped unexpectedly.")
                break
            if sim is not None and sim.poll() is not None:
                print("\n[ERROR] Live Simulator exited unexpectedly (code %d)." % sim.returncode)
                break
    except KeyboardInterrupt:
        print("\n\nStopping Dashboard + Live Monitoring...")
    finally:
        for name, proc in [("Live Simulator", sim), ("AI Server", server)]:
            if proc and proc.poll() is None:
                proc.terminate()
                print(f"[OK] {name} stopped.")
        print("[INFO] Dashboard halted.")
        time.sleep(1)


if __name__ == "__main__":
    multiprocessing.freeze_support()

    if getattr(sys, 'frozen', False) and len(sys.argv) > 1:
        _allowed = {
            os.path.realpath(_path(os.path.join('server', 'ai_server.py'))),
            os.path.realpath(_path(os.path.join('iot', 'simulator.py'))),
        }
        target_script = os.path.realpath(sys.argv[-1])
        if target_script in _allowed:
            runpy.run_path(target_script, run_name="__main__")
            sys.exit(0)

    main()
