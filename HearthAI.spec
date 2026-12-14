# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

ROOT = Path(SPECPATH)

_datas = [
    (str(ROOT / 'hearth_landing.html'), '.'),
    (str(ROOT / 'hearth_dashboard.html'), '.'),
    (str(ROOT / 'server' / 'ai_server.py'), 'server'),
    (str(ROOT / 'iot' / 'simulator.py'), 'iot'),
    (str(ROOT / 'hearth_tabnet.pth'), '.'),
    (str(ROOT / 'static'), 'static'),
]
for _risk_ckpt in (ROOT / 'hearth_risk_tabnet.pth', ROOT / 'trained_models' / 'hearth_risk_tabnet.pth'):
    if _risk_ckpt.exists():
        _datas.append((str(_risk_ckpt), '.'))
        break

a = Analysis(
    [str(ROOT / 'main.py')],
    pathex=[str(ROOT)],
    binaries=[],
    datas=_datas,
    hiddenimports=[
        'flask', 'torch', 'pandas', 'numpy', 'sklearn', 'sqlite3',
        'ui.gui', 'model.engine', 'model.layers', 'model.predictor',
        'data.generator', 'data.logger', 'data.sensor_store',
        'data.results_store', 'data.live_store', 'auth.db',
        'server.ai_server', 'server.alert_engine', 'server.api',
        'server.device_adapter', 'iot.simulator',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'seaborn', 'tkinter'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='HearthAI',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
