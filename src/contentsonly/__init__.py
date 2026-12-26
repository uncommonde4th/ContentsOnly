"""Local document detection and protected cropping."""
from .api import Processor
from .config import Calibration, ProcessorConfig
from .profiles import Profiles
from .exceptions import (ConfigurationError, ContentsOnlyError, InputError, ModelError,
                         OutputConflict, ReadError, WriteError)
from .results import BatchReport, Detection, Diagnostic, FileAction, FileRecord, Result, Status

__all__ = [
    "BatchReport", "Calibration", "Profiles", "Session", "ConfigurationError", "ContentsOnlyError", "Detection", "Diagnostic",
    "FileAction", "FileRecord", "InputError", "ModelError", "OutputConflict", "Processor",
    "ProcessorConfig", "ReadError", "Result", "Status", "WriteError",
]


def __getattr__(name):
    if name == "Session":
        from .sessions import Session
        return Session
    raise AttributeError(name)
