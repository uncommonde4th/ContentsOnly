"""Local document detection and protected cropping."""
from .api import Processor
from .config import ProcessorConfig
from .exceptions import (ConfigurationError, ContentsOnlyError, InputError, ModelError,
                         OutputConflict, ReadError, WriteError)
from .results import BatchReport, Detection, Diagnostic, FileAction, FileRecord, Result, Status

__all__ = [
    "BatchReport", "ConfigurationError", "ContentsOnlyError", "Detection", "Diagnostic",
    "FileAction", "FileRecord", "InputError", "ModelError", "OutputConflict", "Processor",
    "ProcessorConfig", "ReadError", "Result", "Status", "WriteError",
]
