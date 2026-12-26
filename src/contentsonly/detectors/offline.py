"""Import optional backends with offline defaults."""
from contextlib import contextmanager
import os
from pathlib import Path
from threading import RLock

_import_lock = RLock()


@contextmanager
def _flags(**options):
    with _import_lock:
        previous = {key: os.environ.get(key) for key in options}
        try:
            os.environ.update(options)
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def load_yolo(path: str):
    """Set import-time offline flags temporarily and supply an absolute file path."""
    file = Path(path).resolve(strict=True)
    if not file.is_file():
        raise FileNotFoundError(file)
    with _flags(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false"):
        from ultralytics import YOLO
    return YOLO(str(file))


def load_ort():
    """Disable telemetry before the runtime initializes its native environment."""
    with _flags(ORT_DISABLE_TELEMETRY="1"):
        import onnxruntime as ort
        ort.disable_telemetry_events()
    return ort
