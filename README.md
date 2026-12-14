# Hearth AI

**Who needs attention first?** When you are looking after many people at home, a stream of raw vital signs does not answer that. Hearth AI is a home-care monitoring demo that turns simulated readings into patient statuses, risk scores, and alerts on a live dashboard.

> Hearth AI is a demo that runs on synthetic data. It is not a medical device and should not be used for clinical decisions.

## Watch the demo

[![Watch the Hearth AI demo: the live dashboard with patient counts, vital signs, risk leaderboard, and alerts](./docs/images%20%26%20video/hearth-demo-poster.jpg)](./docs/images%20%26%20video/HearthAI%20DEMO.mp4)

**[▶ Watch the full walkthrough](./docs/images%20%26%20video/HearthAI%20DEMO.mp4)** (under a minute, 1080p). It goes from starting the launcher in a terminal, through the landing page and sign-in, to the patient views, live monitor, alerts, and system controls. If GitHub does not play it in the browser, download the file from that page.

## From a reading to a decision

### 1. Readings arrive

A simulator plays the part of home sensors, sending heart rate, blood pressure, temperature, SpO2, and activity over TCP every couple of seconds. A TabNet model classifies each patient as **Healthy**, **Unhealthy**, or **Critical**. A Critical result with low confidence is downgraded to Unhealthy.

### 2. See everyone at once

The overview counts how many patients fall into each status and averages their vital signs, so you get your bearings before opening a single record.

![Hearth AI overview showing patient status counts and a snapshot of simulated vital signs](./docs/images%20%26%20video/hearth-dashboard-overview.jpg)

### 3. Decide who comes first

After seven readings, each patient gets a rolling risk score. The **Risk Leaderboard** ranks the highest scores, and **Live Alerts** raises two kinds of warning:

- **Critical:** the patient has been Critical for three readings in a row, so a single spike does not raise an alert (shown with Stage-1 classification confidence as `% conf`).
- **Predictive:** the Stage-2 risk model estimates a calibrated 48-hour crisis probability of at least 55% (shown as `% risk` alongside the top three driving factors).

![Hearth AI risk leaderboard and live alerts for simulated patients](./docs/images%20%26%20video/hearth-live-alerts.jpg)

### 4. Understand why

Open a patient to see their current status and confidence, how heart rate and oxygen levels have moved, their status history, and which measurements the model paid the most attention to.

![Hearth AI patient detail view showing vital sign trends, a risk score, and a status timeline](./docs/images%20%26%20video/hearth-patient-detail.jpg)

### 5. Keep watching, and share with the right people

The **Patients** tab lists everyone with their latest readings, **Live Monitor** charts how statuses change over the session, and **Alerts** collects what has been raised. From **System**, an admin assigns patients to guardians, who then see only the people assigned to them.

## Try it yourself

**Requirements:** Python 3.11+, pip, and an internet connection for dashboard charts and fonts.

```bash
git clone https://github.com/itzadx-sudo/Hearth-AI.git
cd Hearth-AI
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

The launcher asks for the patient count (default **50**), readings per simulated hour (**12**), seconds per simulated day (**2.0**), and dashboard port (**8050**). Press Enter to accept each default. It then starts the AI server, simulator, and dashboard, and opens the landing page.

| Page | Address |
| --- | --- |
| Landing page | [http://localhost:8050/landing](http://localhost:8050/landing) |
| Dashboard | [http://localhost:8050/](http://localhost:8050/) |

Use your chosen port if you changed it. Press **Ctrl+C** in the launcher terminal to stop.

Both Stage-1 (`hearth_tabnet.pth`) and calibrated Stage-2 (`hearth_risk_tabnet.pth`) checkpoints are committed in the project root and loaded directly from there. If a checkpoint is missing, the launcher offers to generate data and train the models; see [Training](docs/training.md).

### Signing in

- **Admin:** use the **Admin Mode** button for the demo account (`admin` / `adminpassword`). The server creates it at startup if needed.
- **Guardian:** sign up, then ask an admin to assign patient IDs to your account. Display names can be edited in the dashboard.

The demo password is public; the dashboard binds to `127.0.0.1` by default (override via `HEARTH_DASHBOARD_HOST`), so only expose it on a network you trust.

## Under the hood

```text
Simulator → TCP server → TabNet → SQLite → Flask dashboard
```

| Location | Purpose |
| --- | --- |
| `main.py` | Starts the server, simulator, and dashboard |
| `model/` | Model layers, training, and risk inference |
| `server/`, `iot/` | Sensor transport, inference server, alerts, and simulation |
| `data/` | Synthetic data generation and storage |
| `ui/`, `auth/` | Dashboard, accounts, and patient assignments |
| `config.py`, `constants.py`, `paths.py` | Defaults, feature definitions, and runtime paths |

If the model cannot load, the live server falls back to rule-based status scoring in the style of NEWS2, and risk estimates are unavailable.

## Further documentation

- [Architecture](docs/architecture.md): files, processes, storage writes, and TCP framing.
- [Model](docs/model.md): features, model design, risk semantics, and fallback behavior.
- [Training](docs/training.md): launcher training and standalone retraining commands.
- [Configuration and runtime data](docs/configuration.md): defaults, environment variables, database locations, and checkpoint paths.
