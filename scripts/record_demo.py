"""Record the dashboard's data for the online demo.

The online demo (static/demo-mode.js) has no Python server, so it replays a
session recorded with this script. To refresh it:

    1. Start Hearth AI as usual:  python main.py   (accept the defaults)
    2. Wait until the dashboard shows risk scores (about 7 simulated days).
    3. In a second terminal:      python scripts/record_demo.py
    4. Commit the demo-data folder and push.
"""
import http.cookiejar
import json
import time
import urllib.request
from pathlib import Path

BASE = "http://localhost:8050"
OUT = Path(__file__).resolve().parent.parent / "demo-data"
FRAMES = 48          # snapshots in the loop
INTERVAL_S = 4       # matches the dashboard's 4-second refresh
DETAIL_EVERY = 12    # patient detail snapshots are saved every 12th frame


def main():
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    login = urllib.request.Request(
        BASE + "/api/login",
        data=json.dumps({"username": "admin", "password": "adminpassword"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener.open(login).read()
    get = lambda path: json.loads(opener.open(BASE + path).read())

    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.json"):
        old.unlink()
    for f in range(FRAMES):
        started = time.time()
        frame = {name: get("/api/" + name) for name in ("overview", "patients", "live", "alerts")}
        (OUT / f"f{f:03d}.json").write_text(json.dumps(frame, separators=(",", ":")))
        if f % DETAIL_EVERY == 0:
            pids = sorted({p["patient_id"] for p in frame["patients"]})
            details = {
                str(pid): {"detail": get(f"/api/patients/{pid}"), "search": get(f"/api/patient/{pid}")}
                for pid in pids
            }
            (OUT / f"d{f:03d}.json").write_text(json.dumps(details, separators=(",", ":")))
        print(f"Saved frame {f + 1} of {FRAMES}")
        time.sleep(max(0.0, INTERVAL_S - (time.time() - started)))
    manifest = {"frames": FRAMES, "interval_ms": INTERVAL_S * 1000, "detail_every": DETAIL_EVERY}
    (OUT / "manifest.json").write_text(json.dumps(manifest))
    print(f"Done. Saved to {OUT}")


if __name__ == "__main__":
    main()
