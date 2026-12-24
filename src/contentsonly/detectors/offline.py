"""Load trusted local checkpoints without the Ultralytics connectivity probe."""
import os
from pathlib import Path
from threading import RLock

_import_lock = RLock()


def load_yolo(path: str):
    """Set import-time offline flags temporarily and supply an absolute file path."""
    file = Path(path).resolve(strict=True)
    if not file.is_file():
        raise FileNotFoundError(file)
    with _import_lock:
        options = {"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false"}
        previous = {key: os.environ.get(key) for key in options}
        try:
            os.environ.update(options)
            from ultralytics import YOLO
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    return YOLO(str(file))
