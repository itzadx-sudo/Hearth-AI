import os
import platform
import shutil
import sys

if getattr(sys, 'frozen', False) and hasattr(sys, '_MEIPASS'):
    BASE_DIR = sys._MEIPASS
elif getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def _path(filename):
    return os.path.join(BASE_DIR, filename)

_app = "HearthAI"

def _default_data_dir():
    if platform.system() == "Windows":
        return os.path.join(os.getenv('APPDATA', os.path.expanduser("~")), _app)
    elif platform.system() == "Darwin":
        return os.path.join(os.path.expanduser("~"), "Library", "Application Support", _app)
    return os.path.join(os.path.expanduser("~"), f".{_app.lower()}")


DATA_DIR = os.environ.get("HEARTH_DATA_DIR") or _default_data_dir()


def get_data_dir():
    return os.environ.get("HEARTH_DATA_DIR") or DATA_DIR


def _data_path(filename):
    data_dir = get_data_dir()
    os.makedirs(data_dir, exist_ok=True)
    target = os.path.join(data_dir, filename)
    if not os.path.exists(target):
        bundled = _path(filename)
        if os.path.exists(bundled):
            shutil.copy2(bundled, target)
    return target
